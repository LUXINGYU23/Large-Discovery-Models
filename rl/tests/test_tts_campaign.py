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

    attempts = 0
    async def response(request):
        nonlocal attempts
        attempts += 1
        if fault == "rate_limit" and attempts == 1:
            return web.json_response({"error": {"message": "rate limit"}}, status=429,
                                     headers={"retry-after": "0"})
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
            role = next(i for i, name in enumerate(("main", "competitive_alternative", "reconsider", "challenge"))
                        if f"Role: {name}." in json.dumps(messages))
            candidate = {**candidate_template, "model_share": (1.5 if second else 1) + role * 0.05}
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
        from ldm_rl.index import SqliteIndex
        from ldm_rl.providers.config import ModelSpec, ProviderConfig
        from ldm_rl.storage import LocalStorage
        from ldm_rl.tts import campaign as campaign_module

        monkeypatch.setattr(campaign_module, "load_profile", lambda: profile)
        run = Path(os.environ["LDM_TTS_RUN_DIR"]) if "LDM_TTS_RUN_DIR" in os.environ else tmp_path / "run"
        root = run.resolve().parent
        model = ModelSpec("fake", 262144, 32768, "high", "plaintext", {}, {"reasoning": True, "input": ["text"]})
        provider = ProviderConfig("fake", "openai-responses", f"http://localhost:{port}/v1", "none", None, {},
                                  {"max": 0, "base_delay_sec": 1, "max_delay_sec": 60},
                                  "max_output_tokens", {"fake": model})
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            gateway_port = sock.getsockname()[1]
        gateway = multiprocessing.Process(target=_gateway_server, args=({"fake": provider}, root, gateway_port))
        gateway.start()
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", gateway_port), timeout=0.2):
                    break
            except OSError:
                time.sleep(0.1)
        else:
            pytest.fail("gateway did not start")
        ctx = SimpleNamespace(data_root=root, providers={"fake": provider}, gateway_url=f"http://localhost:{gateway_port}",
                              deploy={"tts": {"sidecar_image": os.environ["LDM_TTS_SIDECAR_IMAGE"],
                                              "guest_dir": os.environ["LDM_TTS_GUEST_DIR"],
                                              "guest_cache": os.environ["LDM_TTS_GUEST_CACHE"],
                                              "guest_task_id": "dev_d085"}},
                              storage=LocalStorage(root), index=SqliteIndex(root / "index/ldmrl.sqlite"))
        endpoint = "fake/fake"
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
            worker = multiprocessing.Process(target=run_tts_campaign, args=(case, endpoint, run, ctx))
            worker.start()
            assert interrupted.wait(300), "second round did not reach first evaluation"
            early = (run / "receipts/r1.jsonl").read_bytes()
            os.kill(worker.pid, signal.SIGKILL)
            worker.join(timeout=10)
            assert worker.exitcode == -signal.SIGKILL
            monkeypatch.setattr(EvaluationExecutor, "record", original_record)
            result = run_tts_campaign(case, endpoint, run, ctx, resume=True)
            assert (run / "receipts/r1.jsonl").read_bytes() == early
            assert len((run / "receipts/r2.jsonl").read_text().splitlines()) == 2
        elif fault == "interrupt":
            worker = multiprocessing.Process(target=run_tts_campaign, args=(case, endpoint, run, ctx))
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
            result = run_tts_campaign(case, endpoint, run, ctx, resume=True)
            for index, count in counts.items():
                assert len(index.read_text().splitlines()) == count
        elif fault == "main_no_brief":
            from ldm_rl.tts.coordinator import MainNoBrief

            with pytest.raises(MainNoBrief):
                run_tts_campaign(case, endpoint, run, ctx)
            metadata = json.loads((run / "run.json").read_text())
            assert metadata["stop_reason"] == "main_no_brief" and metadata["stop_round"] == 0
            assert metadata["ended_at"]
            assert json.loads((run / "status.json").read_text())["status"] == "failed"
            recovery.value = True
            result = run_tts_campaign(case, endpoint, run, ctx, resume=True)
        else:
            result = run_tts_campaign(case, endpoint, run, ctx)
        assert result.engine.state.next_round == rounds
        assert json.loads((run / "run.json").read_text())["profile_version"] == profile["version"]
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
            assert row["receipts_path"] == (run / "receipts" / f"r{row['round'] + 1}.jsonl").relative_to(root).as_posix()
            assert (root / row["receipts_path"]).exists()
        nodes = [json.loads(line) for line in (tmp_path / "tables/nodes.jsonl").read_text().splitlines()]
        parents = {node["node_id"]: node["parent_node_id"] for node in nodes}
        for node in nodes:
            parent = node["parent_node_id"]
            while parent is not None:
                assert parent in parents
                parent = parents[parent]
    finally:
        if "gateway" in locals():
            gateway.terminate()
            gateway.join(timeout=10)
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


def test_campaign_registers_route_and_persists_checkpoints(tmp_path, monkeypatch):
    from contextlib import nullcontext

    from ldm_rl.index import SqliteIndex
    from ldm_rl.providers.config import ModelSpec, ProviderConfig
    from ldm_rl.storage import LocalStorage
    from ldm_rl.tts import campaign as module

    case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
    root = tmp_path / "data"
    run = root / "campaigns" / case.case_id / "run1"
    model = ModelSpec("model", 10000, 1234, "high", "plaintext", {}, {})
    provider = ProviderConfig("fake", "openai-responses", "https://example.test/v1", "none", None,
                              {}, {"max": 0}, "max_output_tokens", {model.id: model})
    ctx = SimpleNamespace(data_root=root, providers={"fake": provider}, gateway_url="http://gateway:8000",
                          deploy={"tts": {"sidecar_image": "image", "guest_dir": "guest", "guest_cache": "cache"}},
                          storage=LocalStorage(root), index=SqliteIndex(root / "index/db.sqlite"))
    requests, checkpoints = [], []
    monkeypatch.setattr(module.subprocess, "check_output", lambda *args, **kwargs: "sha256:image\n")
    def gateway(url, method, path, body=None):
        requests.append((method, path, body))
        return {"base_url": "http://gateway:8000/r/campaign-dev_d085-run1"}
    monkeypatch.setattr(module, "_gateway", gateway)
    runtime = SimpleNamespace(sidecar_resources={}, alignment={}, guest=SimpleNamespace(image_ref="guest"))
    monkeypatch.setattr(module, "TeacherPi", lambda *args, **kwargs: nullcontext(runtime))
    monkeypatch.setattr(module, "TeacherTreeExpander", lambda *args: None)
    def run_campaign(request, recipe):
        def checkpoint(state):
            (run / "checkpoint.json").write_text(json.dumps({"state": state}))
            checkpoints.append(state["next_round"])
        engine_runtime = SimpleNamespace(checkpoint=checkpoint)
        request.runtime_hook(engine_runtime)
        engine_runtime.checkpoint({"next_round": 1})
        assert ctx.index.query("campaigns")[0]["next_round"] == 1
        return SimpleNamespace(engine=SimpleNamespace(state=SimpleNamespace(next_round=case.campaign["rounds"])))
    monkeypatch.setattr(module, "run_campaign", run_campaign)
    module.run_tts_campaign(case, "fake/model", run, ctx)
    assert checkpoints == [1]
    assert requests[0][2]["record_prefix"] == f"campaigns/{case.case_id}/run1/gateway"
    assert requests[0][2]["output_cap"] == 1234
    assert requests[-1][0] == "DELETE" and requests[-1][1].split("?", 1)[0] == "/_routes/campaign-dev_d085-run1"
    assert "lease_token=" in requests[-1][1]
    assert ctx.index.query("campaigns")[0]["state"] == "completed"

    # When gateway.local_url is configured, /_routes POST/DELETE use loopback while endpoint keeps public base_url.
    local_urls, seen_endpoints = [], []
    ctx.deploy["gateway"] = {"url": "http://gateway:8000", "local_url": "http://127.0.0.1:8900"}
    def gateway_local(url, method, path, body=None):
        local_urls.append((url, method, path.split("?", 1)[0]))
        return {"base_url": "http://public-frp:18900/r/campaign-dev_d085-run2"}
    monkeypatch.setattr(module, "_gateway", gateway_local)
    monkeypatch.setattr(module, "TeacherPi", lambda case, profile, ep, *a, **kw: seen_endpoints.append(ep.base_url) or nullcontext(runtime))
    module.run_tts_campaign(case, "fake/model", root / "campaigns" / case.case_id / "run2", ctx)
    assert local_urls == [
        ("http://127.0.0.1:8900", "POST", "/_routes"),
        ("http://127.0.0.1:8900", "DELETE", "/_routes/campaign-dev_d085-run2"),
    ]
    assert seen_endpoints == ["http://public-frp:18900/r/campaign-dev_d085-run2"]


def _gateway_server(providers, root, port, probe=None, advertised_host="localhost"):
    import asyncio

    from aiohttp import web

    from ldm_rl.gateway.server import create_app

    app = create_app(providers, root, root / "gateway", f"http://{advertised_host}:{port}")
    if probe is not None:
        secret = providers["deepseek"].key_file.read_bytes().strip()
        run = root / "campaigns/dev_d085/real"
        async def inspect_containers():
            while True:
                ids = subprocess.check_output(
                    ["docker", "ps", "-q", "--filter", f"label=ldm.science.run={run}"], text=True
                ).split()
                for cid in ids:
                    inspected = subprocess.run(["docker", "inspect", cid], capture_output=True, check=False)
                    if inspected.returncode == 0:
                        with probe.get_lock():
                            probe[0] += 1
                            probe[1] += secret in inspected.stdout
                await asyncio.sleep(1)
        async def start_probe(app):
            app["probe_task"] = asyncio.create_task(inspect_containers())
        async def finish_probe(app):
            app["probe_task"].cancel()
            try:
                await app["probe_task"]
            except asyncio.CancelledError:
                pass
            matches = sum(secret in path.read_bytes() for path in run.rglob("*") if path.is_file())
            with probe.get_lock():
                probe[2] = matches
        app.on_startup.append(start_probe)
        app.on_cleanup.append(finish_probe)
    listen_host = "127.0.0.1" if advertised_host == "localhost" else "0.0.0.0"
    web.run_app(app, host=listen_host, port=port, print=None, access_log=None)


@pytest.mark.skipif(os.environ.get("LDM_TTS_GATEWAY_INTEGRATION") != "1", reason="H20 gateway integration only")
@pytest.mark.parametrize(("gateway_host", "rounds"), [("localhost", 2), ("bridge_ip", 1)])
def test_fake_campaign_through_gateway(tmp_path, gateway_host, rounds):
    import yaml

    from ldm_rl.index import SqliteIndex
    from ldm_rl.providers.config import ModelSpec, ProviderConfig, load_deploy
    from ldm_rl.storage import LocalStorage

    def free_port():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    def wait_port(port):
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    return
            except OSError:
                time.sleep(0.1)
        pytest.fail("server did not start")

    root = tmp_path / "data"
    root.mkdir()
    if gateway_host == "bridge_ip":
        gateway_host = subprocess.check_output(
            ["docker", "network", "inspect", "bridge", "--format", "{{(index .IPAM.Config 0).Gateway}}"], text=True
        ).strip()
        assert gateway_host and not gateway_host.startswith("127.")
    upstream_port, gateway_port = free_port(), free_port()
    candidate = {"model_weights": [1, 1, 1], "model_share": 1, "memory": 1, "penetration": 1,
                 "surface_share": 0, "mix": 1, "wind_power": 1, "strat": 1,
                 "mix_depth": 1, "weather": 0}
    model = ModelSpec("fake", 262144, 32768, "high", "plaintext", {"tools": True},
                      {"reasoning": True, "input": ["text"]})
    provider = ProviderConfig("fake", "openai-responses", f"http://127.0.0.1:{upstream_port}/v1", "none", None,
                              {}, {"max": 2, "base_delay_sec": 0.01, "max_delay_sec": 1},
                              "max_output_tokens", {model.id: model})
    providers = {"fake": provider}
    recovery = multiprocessing.Value("b", False)
    upstream = multiprocessing.Process(target=_fake_server, args=(upstream_port, candidate, "rate_limit", recovery))
    gateway = multiprocessing.Process(target=_gateway_server,
                                      args=(providers, root, gateway_port, None, gateway_host))
    upstream.start()
    gateway.start()
    try:
        wait_port(upstream_port)
        wait_port(gateway_port)
        case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
        case = replace(case, candidate={**case.candidate, "submit_max": 2},
                       bo={**case.bo, "selector": {**case.bo["selector"], "k": 2}},
                       campaign={**case.campaign, "rounds": rounds})
        run = root / "campaigns" / case.case_id / "fake"
        deployment = {"data_root": str(root), "gateway": {"url": f"http://{gateway_host}:{gateway_port}"},
                      "tts": {"sidecar_image": os.environ["LDM_TTS_SIDECAR_IMAGE"],
                              "guest_dir": os.environ["LDM_TTS_GUEST_DIR"],
                              "guest_cache": os.environ["LDM_TTS_GUEST_CACHE"],
                              "guest_task_id": "dev_d085"}}
        deploy_path = tmp_path / "deploy.yaml"
        deploy_path.write_text(yaml.safe_dump(deployment))
        deployment = load_deploy(deploy_path)
        ctx = SimpleNamespace(data_root=root, providers=providers, gateway_url=deployment["gateway"]["url"],
                              deploy=deployment, storage=LocalStorage(root), index=SqliteIndex(root / "index/db.sqlite"))
        result = run_tts_campaign(case, "fake/fake", run, ctx)
        assert result.engine.state.next_round == rounds
        for round_number in range(1, rounds + 1):
            leaves_path = run / "harness/branches" / f"round_{round_number:04d}" / "leaves.json"
            leaves = json.loads(leaves_path.read_text())["leaves"]
            assert len(leaves) == 4 and all(leaf["status"] == "ok" for leaf in leaves)
            assert any(item["reason"] is None for leaf in leaves for item in leaf["admission"])
        index = [json.loads(line) for line in (run / "gateway/index.jsonl").read_text().splitlines()]
        exchanges = [json.loads(line) for path in (run / "harness").rglob("provider_index.jsonl")
                     for line in path.read_text().splitlines() if json.loads(line).get("type") == "provider_exchange"]
        assert {row["client_request_id"] for row in index} == {row["requestId"] for row in exchanges}
        assert len(index) == len(exchanges) and any(row["attempts"] > 1 for row in index)
        out = root / "tts_export" / case.case_id / "fake"
        export_tts_tree(run, out, ctx=ctx)
        calls = [json.loads(line) for line in (out / "calls.jsonl").read_text().splitlines()]
        assert any(row["attempts"] > 1 for row in calls)
        assert all((root / row["request_path"]).is_file() for row in calls)
        if rounds == 2:
            from ldm_rl.snapshot.export_snapshots import export_snapshots
            assert export_snapshots(run, root, ctx=ctx) == [f"{case.case_id}/fake/r1"]
            assert ctx.index.query("snapshots")[0]["snapshot_id"] == f"{case.case_id}/fake/r1"
        run_tts_campaign(case, "fake/fake", run, ctx, resume=True)
        assert len((run / "gateway/index.jsonl").read_text().splitlines()) == len(index)
    finally:
        upstream.terminate()
        gateway.terminate()
        upstream.join(timeout=10)
        gateway.join(timeout=10)


@pytest.mark.skipif(os.environ.get("LDM_TTS_REAL_GATEWAY") != "1", reason="authorized H20 DeepSeek smoke only")
def test_deepseek_campaign_through_gateway(tmp_path):
    from ldm_rl.index import SqliteIndex
    from ldm_rl.providers.config import ModelSpec, ProviderConfig
    from ldm_rl.storage import LocalStorage
    from ldm_rl.tts.tree_weights import call_weights, leaf_path, share_counts

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        gateway_port = sock.getsockname()[1]
    root = tmp_path / "data"
    root.mkdir()
    model = ModelSpec("deepseek-v4-flash", 262144, 32768, "high", "plaintext", {"tools": True},
                      {"reasoning": True, "input": ["text"]})
    provider = ProviderConfig("deepseek", "openai-responses", "https://api.deepseek.com/v1", "bearer",
                              Path("/Aidata/shared/xingyulu/ldm-rl/secrets/deepseek_api_key"), {},
                              {"max": 4, "base_delay_sec": 1, "max_delay_sec": 60},
                              "max_output_tokens", {model.id: model})
    providers = {provider.id: provider}
    probe = multiprocessing.Array("i", 3)
    gateway = multiprocessing.Process(target=_gateway_server, args=(providers, root, gateway_port, probe))
    gateway.start()
    try:
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", gateway_port), timeout=0.2):
                    break
            except OSError:
                time.sleep(0.1)
        else:
            pytest.fail("gateway did not start")
        case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
        case = replace(case, candidate={**case.candidate, "submit_max": 2},
                       bo={**case.bo, "selector": {**case.bo["selector"], "k": 1}},
                       campaign={**case.campaign, "rounds": 3})
        run = root / "campaigns" / case.case_id / "real"
        ctx = SimpleNamespace(data_root=root, providers=providers, gateway_url=f"http://localhost:{gateway_port}",
                              deploy={"tts": {"sidecar_image": os.environ["LDM_TTS_SIDECAR_IMAGE"],
                                              "guest_dir": os.environ["LDM_TTS_GUEST_DIR"],
                                              "guest_cache": os.environ["LDM_TTS_GUEST_CACHE"],
                                              "guest_task_id": "dev_d085"}},
                              storage=LocalStorage(root), index=SqliteIndex(root / "index/db.sqlite"))
        result = run_tts_campaign(case, "deepseek/deepseek-v4-flash", run, ctx)
        assert result.engine.state.next_round == 3
        rows = [json.loads(line) for line in (run / "gateway/index.jsonl").read_text().splitlines()]
        exchanges = [json.loads(line) for path in (run / "harness").rglob("provider_index.jsonl")
                     for line in path.read_text().splitlines() if json.loads(line).get("type") == "provider_exchange"]
        assert len(rows) == len(exchanges)
        assert {row["client_request_id"] for row in rows} == {entry["requestId"] for entry in exchanges}
        leaf_indices = list((run / "harness/branches").glob("round_*/sessions/*/turns/*/provider_index.jsonl"))
        inherited = 0
        for index in leaf_indices:
            entries = [json.loads(line) for line in index.read_text().splitlines() if line.strip()]
            entry = next(item for item in entries if item.get("type") == "provider_exchange")
            request = json.loads((index.parent / entry["request"]["artifact"]).read_bytes())
            inherited += any(item.get("type") == "reasoning" for item in request.get("input", [])
                             if isinstance(item, dict))
        print(f"LEAF_REASONING={inherited}/{len(leaf_indices)}")
        assert len(leaf_indices) == 12 and inherited == 12
        out = root / "tts_export" / case.case_id / "real"
        export_tts_tree(run, out, ctx=ctx)
        nodes, calls, leaves = ([json.loads(line) for line in (out / f"{name}.jsonl").read_text().splitlines()]
                                 for name in ("nodes", "calls", "leaves"))
        retained = [leaf["leaf_id"] for leaf in leaves if leaf["status"] == "ok"]
        weights = call_weights(nodes, calls, retained, {leaf: 1.0 for leaf in retained})
        assert all(abs(weight - 1.0) < 1e-12 for weight in weights.values())
        assert retained and all(leaf_path(nodes, calls, leaf) for leaf in retained)
        shares = share_counts(nodes, calls, retained)
        error = max(abs(sum(1 / count for leaf in retained if call_id in leaf_path(nodes, calls, leaf)) - 1)
                    for call_id, count in shares.items())
        print(f"WEIGHT_ERROR={error}")
        assert error < 1e-12
        meta = json.loads((run / "run.json").read_text())
        assert meta["state"] == "completed"
        assert ctx.index.query("campaigns")[0]["state"] == "completed"
    finally:
        run = root / "campaigns/dev_d085/real"
        path = run / "gateway/index.jsonl"
        recorded = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
        meta_path = run / "run.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        usage = {key: meta.get(key) for key in ("input_tokens", "output_tokens")}
        usage.update(calls=len(recorded), attempts=sum(row["attempts"] for row in recorded))
        print("DEEPSEEK_USAGE=" + json.dumps(usage))
        gateway.terminate()
        gateway.join(timeout=30)
        print(f"SECRET_CHECK=containers:{probe[0]} container_matches:{probe[1]} file_matches:{probe[2]}")
        assert gateway.exitcode == 0 and probe[0] > 0 and probe[1] == probe[2] == 0


def _native_fake_server(api, port):
    import asyncio

    from aiohttp import web

    from ldm_rl.testing.fake_upstream.wire import encode

    candidate = {"model_weights": [1, 1, 1], "model_share": 1, "memory": 1, "penetration": 1,
                 "surface_share": 0, "mix": 1, "wind_power": 1, "strat": 1,
                 "mix_depth": 1, "weather": 0}

    async def response(request):
        body = await request.json()
        messages = body.get("messages", body.get("contents", []))
        last = messages[-1] if messages else {}
        is_result = "tool_result" in json.dumps(last) or "functionResponse" in json.dumps(last)
        main = "submit_research" in json.dumps(body.get("tools", []))
        if is_result:
            turn = {"text": "Done."}
        elif main:
            turn = {"function_calls": [{"name": "submit_research", "arguments": {"brief": "Start."}}]}
        else:
            turn = {"function_calls": [
                {"name": "write", "arguments": {"path": "candidate.json", "content": json.dumps(candidate)}},
                {"name": "submit_candidates", "arguments": {"candidates": ["candidate.json"]}},
            ]}
        content_type, chunks = encode(api, turn, "fake", True)
        stream = web.StreamResponse(headers={"Content-Type": content_type})
        await stream.prepare(request)
        for chunk in chunks:
            await stream.write(chunk)
            await asyncio.sleep(0)
        await stream.write_eof()
        return stream

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", response)
    web.run_app(app, host="127.0.0.1", port=port, print=None, access_log=None)


@pytest.mark.skipif(os.environ.get("LDM_TTS_GATEWAY_INTEGRATION") != "1", reason="H20 gateway integration only")
@pytest.mark.parametrize("api", ["anthropic-messages", "google-generative-ai"])
def test_native_replay_campaign_through_gateway(tmp_path, api):
    from ldm_rl.index import SqliteIndex
    from ldm_rl.providers.config import ModelSpec, ProviderConfig
    from ldm_rl.storage import LocalStorage

    def port():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    upstream_port, gateway_port = port(), port()
    root = tmp_path / "data"
    root.mkdir()
    model = ModelSpec("fake", 262144, 32768, "off", "none", {"tools": True},
                      {"reasoning": False, "input": ["text"]})
    suffix = "/v1beta" if api == "google-generative-ai" else ""
    provider = ProviderConfig("fake", api, f"http://127.0.0.1:{upstream_port}{suffix}", "none", None,
                              {}, {"max": 1, "base_delay_sec": 0.01, "max_delay_sec": 1},
                              "generationConfig.maxOutputTokens" if suffix else "max_tokens", {model.id: model})
    providers = {"fake": provider}
    upstream = multiprocessing.Process(target=_native_fake_server, args=(api, upstream_port))
    gateway = multiprocessing.Process(target=_gateway_server, args=(providers, root, gateway_port))
    upstream.start()
    gateway.start()
    try:
        for current in (upstream_port, gateway_port):
            for _ in range(100):
                try:
                    with socket.create_connection(("127.0.0.1", current), timeout=0.2):
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                pytest.fail("server did not start")
        case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
        case = replace(case, candidate={**case.candidate, "submit_max": 2},
                       bo={**case.bo, "selector": {**case.bo["selector"], "k": 1}},
                       campaign={**case.campaign, "rounds": 1})
        run = root / "campaigns" / case.case_id / "native"
        ctx = SimpleNamespace(data_root=root, providers=providers, gateway_url=f"http://localhost:{gateway_port}",
                              deploy={"tts": {"sidecar_image": os.environ["LDM_TTS_SIDECAR_IMAGE"],
                                              "guest_dir": os.environ["LDM_TTS_GUEST_DIR"],
                                              "guest_cache": os.environ["LDM_TTS_GUEST_CACHE"],
                                              "guest_task_id": "dev_d085"}},
                              storage=LocalStorage(root), index=SqliteIndex(root / "index/db.sqlite"))
        result = run_tts_campaign(case, "fake/fake", run, ctx)
        assert result.engine.state.next_round == 1
        leaves = json.loads((run / "harness/branches/round_0001/leaves.json").read_text())["leaves"]
        assert all(leaf["status"] == "ok" for leaf in leaves)
        out = root / "tts_export" / case.case_id / "native"
        export_tts_tree(run, out, ctx=ctx)
        assert (out / "calls.jsonl").read_text().strip()
    finally:
        upstream.terminate()
        gateway.terminate()
        upstream.join(timeout=10)
        gateway.join(timeout=10)


@pytest.mark.skipif(os.environ.get("LDM_TTS_GATEWAY_INTEGRATION") != "1", reason="H20 gateway integration only")
def test_gateway_secret_probe_detects_recorded_value(tmp_path):
    from ldm_rl.providers.config import ModelSpec, ProviderConfig

    root = tmp_path / "data"
    run = root / "campaigns/dev_d085/real"
    run.mkdir(parents=True)
    key = tmp_path / "key"
    key.write_text("synthetic-test-secret")
    (run / "canary").write_text("synthetic-test-secret")
    model = ModelSpec("fake", 1000, 100, "off", "none", {}, {})
    provider = ProviderConfig("deepseek", "openai-responses", "http://localhost", "bearer", key,
                              {}, {"max": 0}, "max_output_tokens", {"fake": model})
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    probe = multiprocessing.Array("i", 3)
    gateway = multiprocessing.Process(target=_gateway_server, args=({"deepseek": provider}, root, port, probe))
    gateway.start()
    try:
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                time.sleep(0.1)
        else:
            pytest.fail("gateway did not start")
    finally:
        gateway.terminate()
        gateway.join(timeout=30)
    assert gateway.exitcode == 0 and probe[2] == 1


def test_evaluator_idempotent_replay_and_partial_compaction(tmp_path):
    from ldm_tts.contracts.evaluation import EvaluationPaused

    from ldm_rl.cases.scorer import ScorerInfraError
    from ldm_rl.tts.campaign import _Evaluator

    def _setup(name: str, eval_fn, *, idempotent_replay: bool, max_workers: int = 2):
        run_dir = tmp_path / name
        (run_dir / "receipts").mkdir(parents=True)
        (run_dir / "budget.json").write_text(json.dumps({"metadata": {"engine_active_selection": {"round_idx": 0}}}))
        adapter = SimpleNamespace(
            case=SimpleNamespace(public={"metric_keys": ["objective"]}),
            evaluate=eval_fn,
        )
        return run_dir, _Evaluator(adapter, run_dir, max_workers=max_workers, idempotent_replay=idempotent_replay)

    def _cand(cid: str):
        return SimpleNamespace(candidate_id=cid, canonical_key=f"k-{cid}")

    # 1. idempotent_replay=True reclaims saved unknown and marks live ambiguous as retryable (ambiguous=False).
    calls = []

    def eval_reclaim(cand):
        calls.append(cand.candidate_id)
        if cand.candidate_id == "c1":
            return (
                {"status": "succeeded", "reason": None, "metrics": {"objective": 1.5}},
                {"status": "succeeded", "metrics": {"objective": 1.5}},
            )
        from ldm_rl.cases.scorer import notify_scorer_dispatch
        notify_scorer_dispatch({"sandbox_id": "sb-amb", "job_id": "j-amb"})
        raise ScorerInfraError("lost SSE", ambiguous=True, sandbox_id="sb-amb", job_id="j-amb")

    rd1, ev1 = _setup("reclaim", eval_reclaim, idempotent_replay=True)
    r1 = rd1 / "receipts" / "r1.jsonl"
    r1.write_text(json.dumps({"candidate_id": "k-c1", "status": "unknown", "in_flight": True}) + "\n")
    with pytest.raises(EvaluationPaused) as exc_info:
        ev1._evaluate_batch([_cand("c1"), _cand("c2")])
    assert getattr(exc_info.value, "ambiguous", False) is False
    assert sorted(calls) == ["c1", "c2"]
    rows = [json.loads(ln) for ln in r1.read_text().splitlines() if ln.strip()]
    # Partial batch compaction preserved succeeded sibling c1 and dropped stale unknown/in_flight/infra_error.
    assert rows == [{"candidate_id": "k-c1", "status": "succeeded", "metrics": {"objective": 1.5}}]

    # 2. idempotent_replay=False preserves unknown receipts across partial compaction and keeps ambiguous=True.
    seen_dispatches = []

    def eval_strict(cand):
        if cand.candidate_id == "c1":
            from ldm_rl.cases.scorer import notify_scorer_dispatch
            notify_scorer_dispatch({"sandbox_id": "sb-1", "job_id": "j-1"})
            return (
                {"status": "succeeded", "reason": None, "metrics": {"objective": 2.0}},
                {"status": "succeeded", "metrics": {"objective": 2.0}},
            )
        raise AssertionError("c2 with saved unknown must not be re-evaluated in strict mode")

    rd2, ev2 = _setup("strict", eval_strict, idempotent_replay=False)
    orig_append = ev2._append_receipt

    def track_append(p, row):
        if row.get("in_flight"):
            seen_dispatches.append(row)
        orig_append(p, row)

    ev2._append_receipt = track_append
    r2 = rd2 / "receipts" / "r1.jsonl"
    r2.write_text(json.dumps({"candidate_id": "k-c2", "status": "unknown", "error": "prior"}) + "\n")
    with pytest.raises(EvaluationPaused) as exc_strict:
        ev2._evaluate_batch([_cand("c1"), _cand("c2")])
    assert getattr(exc_strict.value, "ambiguous", False) is True
    assert len(seen_dispatches) == 1
    assert {"owner_host", "owner_pid", "started_at"}.issubset(seen_dispatches[0])
    rows2 = [json.loads(ln) for ln in r2.read_text().splitlines() if ln.strip()]
    assert {r["candidate_id"]: r["status"] for r in rows2} == {"k-c1": "succeeded", "k-c2": "unknown"}


def test_run_tts_campaign_r0_guard_replay_isolation_and_commit_refresh(tmp_path, monkeypatch):
    from contextlib import nullcontext

    from ldm_rl.tts import campaign as cm

    put_calls = []
    storage = SimpleNamespace(
        put_tree=lambda prefix, d, plain=(): put_calls.append(prefix),
        exists=lambda *a: False,
        get_tree=lambda *a: None,
    )
    index = SimpleNamespace(upsert=lambda *a, **kw: None)
    case_stub = SimpleNamespace(
        case_id="c1",
        version="1",
        backend="discovery_bench",
        scorer={},
        campaign={"rounds": 2, "leaves": 1},
        candidate={"submit_max": 2},
        bo={"selector": {"k": 1, "pool_size": 4}},
        images={"task_image": "t"},
    )
    model_stub = SimpleNamespace(id="m", max_output_tokens=1024, reasoning_visibility="full", thinking="low", context_window=32768)
    prov_stub = SimpleNamespace(id="p", api="openai-responses", base_url="http://127.0.0.1:9999/v1")
    monkeypatch.setattr(cm, "resolve", lambda provs, ref: (prov_stub, model_stub))
    monkeypatch.setattr(cm, "_code_commit", lambda: "new-commit-sha")
    monkeypatch.setattr(cm, "_gateway", lambda *a, **kw: {"base_url": "http://127.0.0.1:8900/r/x"})
    monkeypatch.setattr(cm, "load_profile", lambda: {"version": "v1"})
    monkeypatch.setattr(cm, "build_scorer_runner", lambda *a, **kw: object())
    monkeypatch.setattr(cm, "CaseAdapter", lambda *a, **kw: SimpleNamespace(task_spec=lambda **kw: {}, domain=None, encoder=None))
    monkeypatch.setattr(cm, "TeacherTreeExpander", lambda *a, **kw: None)
    monkeypatch.setattr(
        cm,
        "TeacherPi",
        lambda *a, **kw: nullcontext(SimpleNamespace(guest=None, sidecar_resources={}, alignment={}, remote_environment=None)),
    )

    # 1. Failed R0 with no checkpoint.json unlinks campaign.json and skips OSS put_tree.
    run1 = tmp_path / "data" / "campaigns" / "c1" / "r0fail"
    run1.mkdir(parents=True)
    (run1 / "campaign.json").write_text('{"task": "c1"}')

    def fail_r0(req, recipe):
        assert recipe.evaluator.idempotent_replay is True
        raise RuntimeError("boom at r0")

    monkeypatch.setattr(cm, "run_campaign", fail_r0)
    ctx = SimpleNamespace(
        data_root=tmp_path / "data",
        deploy={"scheduler": {"slots": {"scorer": 2}}, "tts": {"sidecar": {"transport": "process"}, "tool_backend": "gondolin"}},
        providers={},
        gateway_url="http://127.0.0.1:8900",
        storage=storage,
        index=index,
    )
    with pytest.raises(RuntimeError, match="boom at r0"):
        cm.run_tts_campaign(case_stub, "p/m", run1, ctx, resume=False)
    assert not (run1 / "campaign.json").exists()
    assert put_calls == []

    # 2. Resume updates code_commit + preserves commit_history, and isolates replay_exchanges errors.
    run2 = tmp_path / "data" / "campaigns" / "c1" / "res"
    run2.mkdir(parents=True)
    (run2 / "run.json").write_text(json.dumps({"case_id": "c1", "code_commit": "old-commit-sha", "state": "running"}))
    (run2 / "checkpoint.json").write_text(json.dumps({"state": {"next_round": 2}}))
    monkeypatch.setattr(cm, "replay_exchanges", lambda *a, **kw: (_ for _ in ()).throw(ValueError("corrupt sse")))
    monkeypatch.setattr(cm, "run_campaign", lambda req, recipe: SimpleNamespace(engine=SimpleNamespace(state=SimpleNamespace(next_round=2))))
    cm.run_tts_campaign(case_stub, "p/m", run2, ctx, resume=True)
    meta = json.loads((run2 / "run.json").read_text())
    assert meta["code_commit"] == "new-commit-sha"
    assert meta["commit_history"] == ["old-commit-sha"]
    assert meta["state"] == "completed"
    assert put_calls == ["campaigns/c1/res"]


def test_astra_r2_regressions(tmp_path, monkeypatch):
    from contextlib import nullcontext

    from ldm_tts.contracts.evaluation import EvaluationPaused
    from ldm_tts.harness import HarnessError

    from ldm_rl.tts import campaign as cm
    from ldm_rl.tts.expander import TeacherTreeExpander

    # HIGH #1: Expander propagates quota HarnessError AND detects non-raising quota 403 leaf errors.
    def _make_expander(name: str, client_fn):
        rdir = tmp_path / name
        rdir.mkdir(parents=True)
        root = rdir / "harness" / "branches" / "round_0001"
        root.mkdir(parents=True)
        adapter = SimpleNamespace(
            case=SimpleNamespace(direction="minimize", metric="objective", campaign={"rounds": 1},
                               candidate={"submit_max": 1, "suffixes": [".json"], "max_bytes": 1000},
                               public={"metric_keys": ["objective"]}),
            admit=lambda files, history: [],
            fit_gp=lambda h: None,
            gp_snapshot=lambda: {},
        )
        runtime = SimpleNamespace(
            run_dir=rdir,
            profiles=lambda: (),
            client=lambda *a, **kw: nullcontext(SimpleNamespace(config=SimpleNamespace(limits=SimpleNamespace(wall_time_seconds=10)), run_turn=client_fn)),
        )
        exp = TeacherTreeExpander(runtime, adapter)
        exp._snapshot = lambda t, h: {"instruction": "task", "remaining_evaluations": 1, "inputs": rdir}
        commits = []
        exp.coordinator = SimpleNamespace(
            profiles=(),
            prepare=lambda *a: {
                "root": root,
                "plan": {"assignments": [{"profile_id": "research_01", "parent_id": "main_0001"}]},
                "sources": {"research_01": SimpleNamespace(history_cursor=0)},
            },
            commit=lambda *a: commits.append(1),
        )
        return exp, root, commits

    exp1, root1, commits1 = _make_expander("exp_err", lambda *a, **kw: (_ for _ in ()).throw(HarnessError("provider response failed: 401 unauthorized")))
    with pytest.raises(HarnessError, match="401 unauthorized"):
        exp1.expand(SimpleNamespace(round_idx=0, observations=()))
    assert not (root1 / "leaves.json").exists() and commits1 == []

    def write_quota_403(*a, **kw):
        tdir = tmp_path / "exp_403" / "harness" / "branches" / "round_0001" / "sessions" / "research_01" / "turns" / "round_0001_research_01"
        tdir.mkdir(parents=True)
        (tdir / "resp.bin").write_text('{"error":{"code":"insufficient_user_quota"}}')
        (tdir / "provider_index.jsonl").write_text(json.dumps({"type": "provider_exchange", "response": {"status": 403, "artifact": "resp.bin"}}) + "\n")

    exp2, root2, commits2 = _make_expander("exp_403", write_quota_403)
    with pytest.raises(RuntimeError, match="quota/auth"):
        exp2.expand(SimpleNamespace(round_idx=0, observations=()))
    assert not (root2 / "leaves.json").exists() and commits2 == []

    # HIGH #3: Compaction OSS upload failure must NOT mask EvaluationPaused in _evaluate_batch.
    rd3 = tmp_path / "comp_fail"
    (rd3 / "receipts").mkdir(parents=True)
    (rd3 / "budget.json").write_text(json.dumps({"metadata": {"engine_active_selection": {"round_idx": 0}}}))
    adapter3 = SimpleNamespace(
        case=SimpleNamespace(public={"metric_keys": ["objective"]}),
        evaluate=lambda c: (
            ({"status": "succeeded", "reason": None, "metrics": {"objective": 1.0}}, {"status": "succeeded", "metrics": {"objective": 1.0}})
            if c.candidate_id == "A" else (_ for _ in ()).throw(EvaluationPaused("pause on B"))
        ),
    )
    ev3 = cm._Evaluator(adapter3, rd3, max_workers=2, idempotent_replay=True)
    ev3._compact_receipts = lambda *a, **kw: (_ for _ in ()).throw(OSError("oss down"))
    with pytest.raises(EvaluationPaused, match="pause on B"):
        ev3._evaluate_batch([SimpleNamespace(candidate_id="A", canonical_key="kA"), SimpleNamespace(candidate_id="B", canonical_key="kB")])
    assert any(json.loads(ln)["candidate_id"] == "kA" for ln in (rd3 / "receipts" / "r1.jsonl").read_text().splitlines() if ln.strip())

    # HIGH #4: _compact_receipts preserves prior candidate A even when kept_keys only names {B, C}.
    rd4 = tmp_path / "comp_keep"
    (rd4 / "receipts").mkdir(parents=True)
    r4 = rd4 / "receipts" / "r1.jsonl"
    r4.write_text("\n".join([
        json.dumps({"candidate_id": "kA", "status": "succeeded", "metrics": {"objective": 1.0}}),
        json.dumps({"candidate_id": "kB", "status": "unknown", "in_flight": True}),
        json.dumps({"candidate_id": "kB", "status": "succeeded", "metrics": {"objective": 2.0}}),
        json.dumps({"candidate_id": "kC", "status": "infra_error", "error": "blip"}),
    ]) + "\n")
    ev4 = cm._Evaluator(adapter3, rd4, max_workers=2, idempotent_replay=True)
    ev4._compact_receipts(r4, {"kB", "kC"})
    kept = {json.loads(ln)["candidate_id"]: json.loads(ln)["status"] for ln in r4.read_text().splitlines() if ln.strip()}
    assert kept == {"kA": "succeeded", "kB": "succeeded"}

    # Common setup for HIGH #5, #6, #7
    case_stub = SimpleNamespace(
        case_id="c1", version="1", backend="discovery_bench", scorer={},
        campaign={"rounds": 1, "leaves": 1}, candidate={"submit_max": 2},
        bo={"selector": {"k": 1, "pool_size": 4}}, images={"task_image": "t"},
    )
    model_stub = SimpleNamespace(id="m", max_output_tokens=1024, reasoning_visibility="full", thinking="low", context_window=32768)
    prov_stub = SimpleNamespace(id="p", api="openai-responses", base_url="http://127.0.0.1:9999/v1")
    monkeypatch.setattr(cm, "resolve", lambda provs, ref: (prov_stub, model_stub))
    monkeypatch.setattr(cm, "_code_commit", lambda: "c-sha")
    monkeypatch.setattr(cm, "_gateway", lambda *a, **kw: {"base_url": "http://127.0.0.1:8900/r/x"})
    monkeypatch.setattr(cm, "load_profile", lambda: {"version": "v1"})
    monkeypatch.setattr(cm, "build_scorer_runner", lambda *a, **kw: object())
    monkeypatch.setattr(cm, "CaseAdapter", lambda *a, **kw: SimpleNamespace(task_spec=lambda **kw: {}, domain=None, encoder=None))
    monkeypatch.setattr(cm, "TeacherTreeExpander", lambda *a, **kw: None)
    monkeypatch.setattr(cm, "TeacherPi", lambda *a, **kw: nullcontext(SimpleNamespace(guest=None, sidecar_resources={}, alignment={}, remote_environment=None)))
    index = SimpleNamespace(upsert=lambda *a, **kw: None)

    # HIGH #5: Failed R0 with a paid 200 OK gateway call MUST upload to OSS and preserve campaign.json.
    puts5 = []
    ctx5 = SimpleNamespace(
        data_root=tmp_path / "d5",
        deploy={"scheduler": {"slots": {"scorer": 1}}, "tts": {"sidecar": {"transport": "process"}, "tool_backend": "gondolin"}},
        providers={}, gateway_url="http://127.0.0.1:8900", index=index,
        storage=SimpleNamespace(put_tree=lambda p, d, plain=(): puts5.append(p), exists=lambda *a: False, get_tree=lambda *a: None),
    )
    run5 = ctx5.data_root / "campaigns" / "c1" / "r0paid"
    (run5 / "gateway").mkdir(parents=True)
    (run5 / "campaign.json").write_text('{"task": "c1"}')
    (run5 / "gateway" / "index.jsonl").write_text(json.dumps({"seq": 1, "status": 200, "client_request_id": "req-1"}) + "\n")
    monkeypatch.setattr(cm, "run_campaign", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("quota after paid turn")))
    with pytest.raises(RuntimeError, match="quota after paid turn"):
        cm.run_tts_campaign(case_stub, "p/m", run5, ctx5, resume=False)
    assert (run5 / "campaign.json").exists()
    assert puts5 == ["campaigns/c1/r0paid"]

    # HIGH #6: Normal completion MUST propagate final sync/put_tree failure instead of reporting success.
    ctx6 = SimpleNamespace(
        data_root=tmp_path / "d6",
        deploy={"scheduler": {"slots": {"scorer": 1}}, "tts": {"sidecar": {"transport": "process"}, "tool_backend": "gondolin"}},
        providers={}, gateway_url="http://127.0.0.1:8900", index=index,
        storage=SimpleNamespace(put_tree=lambda *a, **kw: (_ for _ in ()).throw(OSError("final upload failed")), exists=lambda *a: False, get_tree=lambda *a: None),
    )
    run6 = ctx6.data_root / "campaigns" / "c1" / "pubfail"
    run6.mkdir(parents=True)
    monkeypatch.setattr(cm, "run_campaign", lambda *a, **kw: SimpleNamespace(engine=SimpleNamespace(state=SimpleNamespace(next_round=1))))
    with pytest.raises(OSError, match="final upload failed"):
        cm.run_tts_campaign(case_stub, "p/m", run6, ctx6, resume=False)

    # HIGH #7: Resume replay failure preserves prior non-zero tokens and records pending request IDs in replay_errors.
    puts7 = []
    ctx7 = SimpleNamespace(
        data_root=tmp_path / "d7",
        deploy={"scheduler": {"slots": {"scorer": 1}}, "tts": {"sidecar": {"transport": "process"}, "tool_backend": "gondolin"}},
        providers={}, gateway_url="http://127.0.0.1:8900", index=index,
        storage=SimpleNamespace(put_tree=lambda p, d, plain=(): puts7.append(p), exists=lambda *a: False, get_tree=lambda *a: None),
    )
    run7 = ctx7.data_root / "campaigns" / "c1" / "repfail"
    (run7 / "gateway").mkdir(parents=True)
    (run7 / "harness" / "t1").mkdir(parents=True)
    (run7 / "run.json").write_text(json.dumps({"case_id": "c1", "code_commit": "c-sha", "input_tokens": 500, "output_tokens": 120, "state": "running"}))
    (run7 / "checkpoint.json").write_text(json.dumps({"state": {"next_round": 1}}))
    (run7 / "gateway" / "index.jsonl").write_text(json.dumps({"seq": 1, "status": 200, "client_request_id": "req-pending"}) + "\n")
    (run7 / "harness" / "t1" / "provider_index.jsonl").write_text(json.dumps({"type": "provider_exchange", "requestId": "req-pending", "response": {"artifact": "r.bin"}}) + "\n")
    monkeypatch.setattr(cm, "replay_exchanges", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("node died")))
    monkeypatch.setattr(cm, "run_campaign", lambda *a, **kw: SimpleNamespace(engine=SimpleNamespace(state=SimpleNamespace(next_round=1))))
    cm.run_tts_campaign(case_stub, "p/m", run7, ctx7, resume=True)
    meta7 = json.loads((run7 / "run.json").read_text())
    assert meta7["input_tokens"] == 500 and meta7["output_tokens"] == 120
    assert meta7["replay_errors"] == ["req-pending"]
    assert puts7 == ["campaigns/c1/repfail"]


def test_astra_r2_closure_regressions(tmp_path, monkeypatch):
    from contextlib import nullcontext

    from ldm_tts.contracts.evaluation import EvaluationPaused

    from ldm_rl.cases.scorer import ScorerInfraError
    from ldm_rl.tts import campaign as cm
    from ldm_rl.tts import expander as ex_mod
    from ldm_rl.tts.coordinator import MainNoBrief

    # R2 HIGH #1: Recovered leaf with status="ok" and empty proposals (duplicates) ignores stale 402.
    rdir = tmp_path / "exp_ok_dup"
    root = rdir / "harness" / "branches" / "round_0001"
    tdir = root / "sessions" / "research_01" / "turns" / "round_0001_research_01"
    tdir.mkdir(parents=True)
    (tdir / "provider_index.jsonl").write_text(json.dumps({"type": "provider_exchange", "response": {"status": 402, "artifact": "r.bin"}}) + "\n")
    adapter = SimpleNamespace(
        case=SimpleNamespace(direction="minimize", metric="objective", campaign={"rounds": 1},
                           candidate={"submit_max": 1, "suffixes": [".json"], "max_bytes": 1000},
                           public={"metric_keys": ["objective"]}),
        admit=lambda files, history: [], fit_gp=lambda h: None, gp_snapshot=lambda: {},
    )
    runtime = SimpleNamespace(run_dir=rdir, profiles=lambda: (), client=lambda *a, **kw: nullcontext(SimpleNamespace(config=SimpleNamespace(limits=SimpleNamespace(wall_time_seconds=10)), run_turn=lambda *a, **kw: None)))
    exp = ex_mod.TeacherTreeExpander(runtime, adapter)
    exp._snapshot = lambda t, h: {"instruction": "task", "remaining_evaluations": 1, "inputs": rdir}
    commits = []
    exp.coordinator = SimpleNamespace(profiles=(), prepare=lambda *a: {"root": root, "plan": {"assignments": [{"profile_id": "research_01", "parent_id": "main_0001"}]}, "sources": {"research_01": SimpleNamespace(history_cursor=0)}}, commit=lambda *a: commits.append(1))
    monkeypatch.setattr(ex_mod, "classify_leaf", lambda *a: SimpleNamespace(status="ok", failure=None, resumed=True, submission=[]))
    res = exp.expand(SimpleNamespace(round_idx=0, observations=()))
    assert res.proposals == () and (root / "leaves.json").exists() and commits == [1]

    # R2 HIGH #2: OSS upload error persisting infra_error marker inside except ScorerInfraError must NOT mask EvaluationPaused.
    rd2 = tmp_path / "infra_append_fail"
    (rd2 / "receipts").mkdir(parents=True)
    (rd2 / "budget.json").write_text(json.dumps({"metadata": {"engine_active_selection": {"round_idx": 0}}}))
    ev2 = cm._Evaluator(
        SimpleNamespace(
            case=SimpleNamespace(public={"metric_keys": ["objective"]}),
            evaluate=lambda c: (_ for _ in ()).throw(ScorerInfraError("lost", ambiguous=True)),
        ),
        rd2, max_workers=2, idempotent_replay=True,
    )
    ev2._append_receipt = lambda *a, **kw: (_ for _ in ()).throw(OSError("oss write failed"))
    with pytest.raises(EvaluationPaused, match="reclaimable scorer failure"):
        ev2._evaluate_batch([SimpleNamespace(candidate_id="A", canonical_key="kA"), SimpleNamespace(candidate_id="B", canonical_key="kB")])

    # R2 HIGH #3 & #4: Paid R0 quota error and MainNoBrief MUST propagate final sync/put_tree failures.
    case_stub = SimpleNamespace(case_id="c1", version="1", backend="discovery_bench", scorer={}, campaign={"rounds": 1, "leaves": 1}, candidate={"submit_max": 2}, bo={"selector": {"k": 1, "pool_size": 4}}, images={"task_image": "t"})
    model_stub = SimpleNamespace(id="m", max_output_tokens=1024, reasoning_visibility="full", thinking="low", context_window=32768)
    prov_stub = SimpleNamespace(id="p", api="openai-responses", base_url="http://127.0.0.1:9999/v1")
    monkeypatch.setattr(cm, "resolve", lambda provs, ref: (prov_stub, model_stub))
    monkeypatch.setattr(cm, "_code_commit", lambda: "c-sha")
    monkeypatch.setattr(cm, "_gateway", lambda *a, **kw: {"base_url": "http://127.0.0.1:8900/r/x"})
    monkeypatch.setattr(cm, "load_profile", lambda: {"version": "v1"})
    monkeypatch.setattr(cm, "build_scorer_runner", lambda *a, **kw: object())
    monkeypatch.setattr(cm, "CaseAdapter", lambda *a, **kw: SimpleNamespace(task_spec=lambda **kw: {}, domain=None, encoder=None))
    monkeypatch.setattr(cm, "TeacherTreeExpander", lambda *a, **kw: None)
    monkeypatch.setattr(cm, "TeacherPi", lambda *a, **kw: nullcontext(SimpleNamespace(guest=None, sidecar_resources={}, alignment={}, remote_environment=None)))
    ctx_fail = SimpleNamespace(
        data_root=tmp_path / "df",
        deploy={"scheduler": {"slots": {"scorer": 1}}, "tts": {"sidecar": {"transport": "process"}, "tool_backend": "gondolin"}},
        providers={}, gateway_url="http://127.0.0.1:8900", index=SimpleNamespace(upsert=lambda *a, **kw: None),
        storage=SimpleNamespace(put_tree=lambda *a, **kw: (_ for _ in ()).throw(OSError("oss final down")), exists=lambda *a: False, get_tree=lambda *a: None),
    )
    run_q = ctx_fail.data_root / "campaigns" / "c1" / "qpaid"
    (run_q / "gateway").mkdir(parents=True)
    (run_q / "gateway" / "index.jsonl").write_text('{"seq":1,"status":200}\n')
    monkeypatch.setattr(cm, "run_campaign", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("provider response failed: insufficient_quota")))
    with pytest.raises(OSError, match="oss final down"):
        cm.run_tts_campaign(case_stub, "p/m", run_q, ctx_fail, resume=False)

    run_m = ctx_fail.data_root / "campaigns" / "c1" / "mnb"
    run_m.mkdir(parents=True)
    monkeypatch.setattr(cm, "run_campaign", lambda *a, **kw: (_ for _ in ()).throw(MainNoBrief(0)))
    with pytest.raises(OSError, match="oss final down"):
        cm.run_tts_campaign(case_stub, "p/m", run_m, ctx_fail, resume=False)
