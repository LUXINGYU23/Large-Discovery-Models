"""H20 fake-model smoke for the complete teacher campaign."""

import json
import multiprocessing
import os
import signal
import socket
import subprocess
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from ldm_rl.cases.config import load_case
from ldm_rl.profile import load_profile
from ldm_rl.tts.campaign import run_tts_campaign
from ldm_rl.tts.export_tts_tree import export_tts_tree


def test_main_message_uses_previous_panel_cursor(tmp_path, monkeypatch):
    from contextlib import nullcontext

    import ldm_rl.tts.coordinator as module

    turns = []
    client = SimpleNamespace(config=SimpleNamespace(limits=SimpleNamespace(wall_time_seconds=1)))

    def run_turn(items, **kwargs):
        turns.extend(items)
        return (SimpleNamespace(submission_status="accepted", submission={"brief": "brief"},
                                artifacts={"session": "session"}),)

    client.run_turn = run_turn
    runtime = SimpleNamespace(run_dir=tmp_path, case=SimpleNamespace(metric="score", direction="minimize",
                                                                     campaign={"rounds": 3}),
                              profiles=lambda *args, **kwargs: (),
                              client=lambda *args, **kwargs: nullcontext(client))
    coordinator = module.TeacherCoordinator(runtime)
    coordinator.tree = SimpleNamespace(prepare=lambda *args: {}, materialize=lambda plan: {})
    monkeypatch.setattr(module, "snapshot_fork", lambda *args: None)
    state = {"instruction": "task", "remaining_evaluations": 4, "inputs": tmp_path}
    history = [{"id": i} for i in range(20)]
    coordinator.prepare(0, [], [], state)
    assert json.loads(turns[-1].message)["new_measurements"] == []
    panel = tmp_path / "harness/branches/round_0001/panel.json"
    panel.parent.mkdir(parents=True, exist_ok=True)
    panel.write_text(json.dumps({"history_count": 18}))
    coordinator.prepare(1, history, [], state)
    payload = json.loads(turns[-1].message)
    assert payload["new_measurements"] == history[18:]
    assert payload["recent_measurements"] == history[-16:]
    assert turns[-1].history_from_seq == 18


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
            if fault == "evaluation_resume":
                user = json.dumps(messages[latest_user])
                round_number = next(i for i in range(3) if f"Round {i} of 3" in user)
                role = next(i for i, name in enumerate(("main", "competitive_alternative", "reconsider", "challenge"))
                            if f"Role: {name}." in user)
                candidate["model_share"] = 1 + round_number * 0.4 + role * 0.05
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
    fault = os.environ.get("LDM_TTS_FAULT", "")
    case = replace(case, candidate={**case.candidate, "submit_max": 2},
                   bo={**case.bo, "selector": {**case.bo["selector"], "k": 2 if fault == "evaluation_resume" else 1}},
                   campaign={**case.campaign, "rounds": rounds})
    profile = load_profile()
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
        inspected = []
        stop_monitor = threading.Event()

        def inspect_sidecars():
            while not stop_monitor.wait(0.1):
                ids = subprocess.check_output(
                    ["docker", "ps", "-q", "--filter", f"label=ldm.science.run={run.resolve()}"], text=True
                ).split()
                for container in ids:
                    proc = subprocess.run(["docker", "inspect", "--format",
                                           "{{.HostConfig.NanoCpus}} {{.HostConfig.Memory}}", container],
                                          capture_output=True, text=True, check=False)
                    if proc.returncode == 0:
                        inspected.append(proc.stdout.strip())

        monitor = threading.Thread(target=inspect_sidecars, daemon=True)
        monitor.start()
        if fault == "evaluation_resume":
            from ldm_tts.engine.evaluation import EvaluationExecutor

            original_record = EvaluationExecutor.record
            interrupted = multiprocessing.Event()

            def pause_after_first(self, state, candidate, result, round_idx):
                original_record(self, state, candidate, result, round_idx)
                if round_idx == 1:
                    interrupted.set()
                    while True:
                        time.sleep(1)

            monkeypatch.setattr(EvaluationExecutor, "record", pause_after_first)
            worker = multiprocessing.Process(target=run_tts_campaign, args=(case, profile, endpoint, run))
            worker.start()
            assert interrupted.wait(300), "second round did not reach first evaluation"
            early = (run / "receipts/r1.jsonl").read_bytes()
            os.kill(worker.pid, signal.SIGKILL)
            worker.join(timeout=10)
            assert worker.exitcode == -signal.SIGKILL
            monkeypatch.setattr(EvaluationExecutor, "record", original_record)
            result = run_tts_campaign(case, profile, endpoint, run, resume=True)
            assert (run / "receipts/r1.jsonl").read_bytes() == early
            assert len((run / "receipts/r2.jsonl").read_text().splitlines()) == 2
        elif fault == "interrupt":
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
        assert json.loads((run / "run.json").read_text())["profile_version"] == "v1.1"
        for t in range(rounds):
            leaves = json.loads((run / f"harness/branches/round_{t + 1:04d}/leaves.json").read_text())["leaves"]
            if fault and fault not in ("main_no_brief", "interrupt", "evaluation_resume"):
                assert len(leaves) == 4 and all(item["status"] == "ok" for item in leaves[:3]), (leaves, errors)
                expected = {
                    "provider_error": ("infra_failure", "provider_error"),
                    "no_submission": ("policy_failure", "no_submission"),
                    "timeout": ("policy_failure", "timeout"),
                }[fault]
                assert (leaves[3]["status"], leaves[3]["failure"]) == expected
            else:
                assert len(leaves) == 4 and all(item["status"] == "ok" for item in leaves), (leaves, errors)
        assert len(result.engine.state.observations) == rounds * (2 if fault == "evaluation_resume" else 1)
        stop_monitor.set()
        monitor.join(timeout=10)
        assert inspected and set(inspected) == {"17000000000 35433480192"}, inspected
        print("SIDECAR_INSPECT=" + json.dumps(sorted(set(inspected))))
        resources = json.loads((run / "run.json").read_text())["sidecar_resources"]
        assert resources["cpus"] == 17 and resources["memory_mb"] == 33792
        export_tts_tree(run, tmp_path / "tables")
        assert len((tmp_path / "tables/leaves.jsonl").read_text().splitlines()) == 4 * rounds
        exported_rounds = [json.loads(line) for line in (tmp_path / "tables/rounds.jsonl").read_text().splitlines()]
        for row in exported_rounds:
            assert row["receipts_path"] == str(run / "receipts" / f"r{row['round'] + 1}.jsonl")
            assert Path(row["receipts_path"]).exists()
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
    for index, profile in enumerate(profiles):
        path = root / "sessions" / profile.profile_id / "turns" / f"round_0001_{profile.profile_id}" / "x.json"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"\xff") if index == 0 else path.write_text(submitted)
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
    assert len(result.proposals) == 3 and len(record["leaves"]) == 4
    ids = [leaf["admission"][0]["canonical_id"] for leaf in record["leaves"]]
    assert ids[0] is None and len(set(ids[1:])) == 1 and ids[1]
    assert record["leaves"][0]["admission"][0]["reason"] == "invalid_candidate_file"
    assert all(leaf["submission"][0]["ordinal"] == 0 for leaf in record["leaves"])
    assert json.loads((tmp_path / "gp/r0.json").read_text())["available"] is False
    persisted = (root / "leaves.json").read_bytes()

    def unexpected_client(*args, **kwargs):
        pytest.fail("a durable leaf batch must not run again")

    fake_runtime.client = unexpected_client
    repeated = expander.expand(ExpansionRequest(round_idx=0, reservoir_size=16))
    assert len(repeated.proposals) == 3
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


def test_snapshot_externalizes_large_and_bundle_candidates(tmp_path, monkeypatch):
    import base64

    from ldm_rl.tts import expander as module

    case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
    case = replace(case, candidate={**case.candidate, "history_inline_max_bytes": 10})
    runtime = SimpleNamespace(run_dir=tmp_path)
    adapter = SimpleNamespace(
        case=case, domain=SimpleNamespace(case={"candidate_filename": "candidate.json"}),
        public_view=lambda: {"instruction": "task", "files": []},
        fit_gp=lambda history: None, gp_snapshot=dict,
    )
    monkeypatch.setattr(module, "TeacherCoordinator", lambda _: None)
    expander = module.TeacherTreeExpander(runtime, adapter)
    small, large = '{"x":1}', '{"content":"large"}'
    history = [{"candidate_id": "small", "candidate": small},
               {"candidate_id": "large", "candidate": large}]
    expander._snapshot(1, history)
    visible = tmp_path / "inputs/r1"
    rows = json.loads((visible / "history.json").read_text())["observations"]
    assert rows[0]["candidate"] == small
    assert rows[1]["candidate"] == "history/large/candidate.json"
    assert (visible / rows[1]["candidate"]).read_bytes() == large.encode()
    assert history[1]["candidate"] == large

    adapter.domain.case = {"candidate_format": "bundle", "artifact_paths": ["a.bin", "nested/b.txt"]}
    files = {"a.bin": b"\x00\xff", "nested/b.txt": b"other"}
    bundle = json.dumps({"$ldm_files": {name: base64.b64encode(data).decode() for name, data in files.items()}})
    expander._snapshot(2, [{"candidate_id": "bundle", "candidate": bundle}])
    visible = tmp_path / "inputs/r2"
    paths = json.loads((visible / "history.json").read_text())["observations"][0]["candidate"]
    assert paths == ["history/bundle/a.bin", "history/bundle/nested/b.txt"]
    assert [(visible / path).read_bytes() for path in paths] == list(files.values())
