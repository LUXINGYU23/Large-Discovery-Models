"""H20 fake-model smoke for the complete teacher campaign."""

import json
import multiprocessing
import os
import signal
import socket
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from ldm_rl.cases.config import load_case
from ldm_rl.profile import load_profile
from ldm_rl.tts.campaign import run_tts_campaign
from ldm_rl.tts.export_tts_tree import export_tts_tree


def _fake_server(port, candidate, fault, recovery):
    import asyncio

    from aiohttp import web

    from ldm_rl.testing.fake_model import _events, _response

    async def response(request):
        body = await request.json()
        messages = body["input"]
        latest_user = max(i for i, item in enumerate(messages) if item.get("role") == "user")
        after = messages[latest_user + 1:]
        main = any(tool.get("name") == "submit_research" for tool in body["tools"])
        challenge = not main and "Role: challenge." in json.dumps(messages)
        if main and fault == "main_no_brief" and not recovery.value:
            turn = {"text": "No brief."}
        elif challenge and fault == "interrupt" and not recovery.value:
            while not recovery.value:
                await asyncio.sleep(0.1)
            turn = {"text": "Interrupted."}
        elif challenge and fault == "provider_error":
            return web.json_response({"error": {"message": "injected server error"}}, status=500)
        elif challenge and fault == "no_submission":
            turn = {"text": "No submission."}
        elif challenge and fault == "timeout":
            turn = {"function_calls": [{"name": "bash", "arguments": {"command": "sleep 90"}}]}
        elif any(item.get("type") == "function_call" for item in after):
            turn = {"text": "Done."}
        elif main:
            turn = {"function_calls": [{"name": "submit_research", "arguments": {"brief": "Start."}}]}
        else:
            second = "Round 1 of 2" in json.dumps(messages[latest_user])
            candidate = {**candidate_template, "model_share": 1.5 if second else 1}
            turn = {"function_calls": [
                {"name": "write", "arguments": {"path": "candidate.json", "content": json.dumps(candidate)}},
                {"name": "submit_candidates", "arguments": {"candidates": ["candidate.json"]}},
            ]}
        result = _response(turn, body.get("model", "fake"))
        stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await stream.prepare(request)
        for event in _events(result):
            await stream.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())
        await stream.write(b"data: [DONE]\n\n")
        await stream.write_eof()
        return stream

    candidate_template = candidate
    app = web.Application()
    app.router.add_post("/v1/responses", response)
    web.run_app(app, host="127.0.0.1", port=port, print=None, access_log=None)


@pytest.mark.skipif(os.environ.get("LDM_TTS_INTEGRATION") != "1", reason="H20 sidecar integration only")
def test_one_round_fake_model(tmp_path, monkeypatch):
    import ldm_rl.tts.expander as expander_module

    classify = expander_module.classify_leaf
    errors = []

    def capture_error(root, profile, turn, error):
        if error:
            errors.append(error)
        return classify(root, profile, turn, error)

    monkeypatch.setattr(expander_module, "classify_leaf", capture_error)
    case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
    rounds = int(os.environ.get("LDM_TTS_SMOKE_ROUNDS", "1"))
    case = replace(case, candidate={**case.candidate, "submit_max": 2},
                   bo={**case.bo, "selector": {**case.bo["selector"], "k": 1}},
                   campaign={**case.campaign, "rounds": rounds})
    profile = load_profile()
    fault = os.environ.get("LDM_TTS_FAULT", "")
    profile["limits"]["wall_time_sec"] = 30 if fault == "timeout" else 15 if fault == "provider_error" else 120
    profile["nudge"]["max"] = 2 if fault in ("no_submission", "main_no_brief") else 0
    candidate = {"model_weights": [1, 1, 1], "model_share": 1, "memory": 1, "penetration": 1,
                 "surface_share": 0, "mix": 1, "wind_power": 1, "strat": 1,
                 "mix_depth": 1, "weather": 0}
    key = tmp_path / "key"
    key.write_text("fake-key")
    monkeypatch.setenv("LDM_TTS_KEY_FILE", str(key))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    recovery = multiprocessing.Value("b", False)
    process = multiprocessing.Process(target=_fake_server, args=(port, candidate, fault, recovery))
    process.start()
    try:
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                time.sleep(0.1)
        endpoint = SimpleNamespace(base_url=f"http://localhost:{port}/v1", model="fake", api="openai-responses")
        run = Path(os.environ["LDM_TTS_RUN_DIR"]) if "LDM_TTS_RUN_DIR" in os.environ else tmp_path / "run"
        if fault == "interrupt":
            worker = multiprocessing.Process(target=run_tts_campaign, args=(case, profile, endpoint, run))
            worker.start()
            branch = run / "harness/branches/round_0001"
            deadline = time.monotonic() + 90
            committed = []
            while time.monotonic() < deadline:
                committed = list((branch / "turns").glob("*/turn_committed.json"))
                if committed:
                    break
                if worker.exitcode is not None:
                    break
                time.sleep(0.2)
            if not committed or not worker.is_alive():
                if worker.is_alive():
                    worker.terminate()
                    worker.join(timeout=10)
                pytest.fail("no leaf committed before interruption")
            counts = {}
            for path in committed:
                payload = json.loads(path.read_text())
                index = branch / "sessions" / payload["profileId"] / "turns" / payload["turnId"] / "provider_index.jsonl"
                counts[index] = len(index.read_text().splitlines())
            os.kill(worker.pid, signal.SIGKILL)
            worker.join(timeout=10)
            assert worker.exitcode == -signal.SIGKILL
            command = ["docker", "ps", "-aq", "--filter", f"label=ldm.science.run={run.resolve()}"]
            try:
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    ids = subprocess.check_output(command, text=True).split()
                    if not ids:
                        break
                    time.sleep(0.5)
                assert not ids, f"sidecar containers survived parent death: {ids}"
            finally:
                ids = subprocess.check_output(command, text=True).split()
                if ids:
                    subprocess.run(["docker", "rm", "-f", *ids], check=True, capture_output=True)
            recovery.value = True
            result = run_tts_campaign(case, profile, endpoint, run, resume=True)
            for index, count in counts.items():
                assert len(index.read_text().splitlines()) == count
        elif fault == "main_no_brief":
            from ldm_rl.tts.coordinator import MainNoBrief

            with pytest.raises(MainNoBrief):
                run_tts_campaign(case, profile, endpoint, run)
            metadata = json.loads((run / "run.json").read_text())
            assert metadata["stop_reason"] == "main_no_brief" and metadata["stop_round"] == 0
            assert metadata["ended_at"]
            assert json.loads((run / "status.json").read_text())["status"] == "failed"
            recovery.value = True
            result = run_tts_campaign(case, profile, endpoint, run, resume=True)
        else:
            result = run_tts_campaign(case, profile, endpoint, run)
        assert result.engine.state.next_round == rounds
        for t in range(rounds):
            leaves = json.loads((run / f"harness/branches/round_{t + 1:04d}/leaves.json").read_text())["leaves"]
            if fault and fault not in ("main_no_brief", "interrupt"):
                assert len(leaves) == 4 and all(item["status"] == "ok" for item in leaves[:3]), (leaves, errors)
                expected = {
                    "provider_error": ("infra_failure", "provider_error"),
                    "no_submission": ("policy_failure", "no_submission"),
                    "timeout": ("policy_failure", "timeout"),
                }[fault]
                assert (leaves[3]["status"], leaves[3]["failure"]) == expected
            else:
                assert len(leaves) == 4 and all(item["status"] == "ok" for item in leaves), (leaves, errors)
        assert len(result.engine.state.observations) == rounds
        export_tts_tree(run, tmp_path / "tables")
        assert len((tmp_path / "tables/leaves.jsonl").read_text().splitlines()) == 4 * rounds
        nodes = [json.loads(line) for line in (tmp_path / "tables/nodes.jsonl").read_text().splitlines()]
        parents = {node["node_id"]: node["parent_node_id"] for node in nodes}
        for node in nodes:
            parent = node["parent_node_id"]
            while parent is not None:
                assert parent in parents
                parent = parents[parent]
    finally:
        process.terminate()
        process.join(timeout=10)


def test_expander_preserves_leaf_submissions_and_admission(tmp_path, monkeypatch):
    from contextlib import nullcontext

    from ldm_tts.engine.expansion import ExpansionRequest

    import ldm_rl.tts.expander as module
    from ldm_rl.cases.adapter import CaseAdapter
    from ldm_rl.tts.leaf import LeafResult

    case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
    profiles = [SimpleNamespace(profile_id=f"research_{i:02d}") for i in range(1, 5)]
    root = tmp_path / "harness/branches/round_0001"
    assignments = [{"profile_id": p.profile_id, "parent_id": "main_0001"} for p in profiles]
    prepared = {"root": root, "sources": {p.profile_id: SimpleNamespace(history_cursor=0) for p in profiles},
                "plan": {"assignments": assignments}}
    submitted = json.dumps({"model_weights": [1, 1, 1], "model_share": 1, "memory": 1,
                            "penetration": 1, "surface_share": 0, "mix": 1, "wind_power": 1,
                            "strat": 1, "mix_depth": 1, "weather": 0})
    for profile in profiles:
        path = root / "sessions" / profile.profile_id / "turns" / f"round_0001_{profile.profile_id}" / "x.json"
        path.parent.mkdir(parents=True)
        path.write_text(submitted)
    client = SimpleNamespace(config=SimpleNamespace(limits=SimpleNamespace(wall_time_seconds=1)),
                             run_turn=lambda *args, **kwargs: None)
    fake_runtime = SimpleNamespace(run_dir=tmp_path, case=case, client=lambda *args, **kwargs: nullcontext(client))
    coordinator = SimpleNamespace(profiles=profiles, prepare=lambda *args: prepared,
                                  commit=lambda *args: None)
    monkeypatch.setattr(module, "TeacherCoordinator", lambda _: coordinator)
    monkeypatch.setattr(module, "classify_leaf", lambda _, profile, turn, error: LeafResult(
        profile, turn, "ok", None, False,
        [{"ordinal": 0, "relative_path": "candidate.json", "file": "x.json", "size_bytes": len(submitted)}],
    ))
    expander = module.TeacherTreeExpander(fake_runtime, CaseAdapter(case))
    result = expander.expand(ExpansionRequest(round_idx=0, reservoir_size=16))
    record = json.loads((root / "leaves.json").read_text())
    assert len(result.proposals) == len(record["leaves"]) == 4
    ids = [leaf["admission"][0]["canonical_id"] for leaf in record["leaves"]]
    assert len(set(ids)) == 1 and ids[0]
    assert all(leaf["submission"][0]["ordinal"] == 0 for leaf in record["leaves"])
    assert json.loads((tmp_path / "gp/r0.json").read_text())["available"] is False
    persisted = (root / "leaves.json").read_bytes()

    def unexpected_client(*args, **kwargs):
        pytest.fail("a durable leaf batch must not run again")

    fake_runtime.client = unexpected_client
    repeated = expander.expand(ExpansionRequest(round_idx=0, reservoir_size=16))
    assert len(repeated.proposals) == 4
    assert (root / "leaves.json").read_bytes() == persisted


@pytest.mark.skipif(os.environ.get("LDM_TTS_REAL") != "1", reason="authorized H20 teacher smoke only")
def test_one_round_real_teacher(tmp_path):
    from ldm_rl.episode.spec import ModelEndpoint
    from ldm_rl.tools.calls import parse_response

    case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
    case = replace(case, candidate={**case.candidate, "submit_max": 2},
                   bo={**case.bo, "selector": {**case.bo["selector"], "k": 1}},
                   campaign={**case.campaign, "rounds": 1})
    endpoint = ModelEndpoint(base_url="https://api.deepseek.com/v1", model="deepseek-v4-flash",
                             api="openai-responses")
    run = Path(os.environ["LDM_TTS_RUN_DIR"])
    try:
        result = run_tts_campaign(case, load_profile(), endpoint, run)
        assert result.engine.state.next_round == 1
        export_tts_tree(run, tmp_path / "tables")
        rows = [json.loads(line) for line in (tmp_path / "tables/leaves.jsonl").read_text().splitlines()]
        assert len(rows) == 4 and any(row["status"] == "ok" for row in rows)
    finally:
        usage = {"provider_calls": 0, "successful_calls": 0, "input_tokens": 0, "output_tokens": 0}
        for index in (run / "harness").rglob("provider_index.jsonl"):
            for line in index.read_text().splitlines():
                item = json.loads(line)
                if item.get("type") != "provider_exchange":
                    continue
                usage["provider_calls"] += 1
                if 200 <= item["response"]["status"] < 300:
                    usage["successful_calls"] += 1
                    response = parse_response((index.parent / item["response"]["artifact"]).read_bytes())
                    for key in ("input_tokens", "output_tokens"):
                        usage[key] += response["usage"].get(key, 0)
        print("TEACHER_USAGE=" + json.dumps(usage, sort_keys=True))
