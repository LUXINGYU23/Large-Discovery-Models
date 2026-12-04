"""Opt-in H20 real Episode -> scorer -> reward -> next snapshot exercise."""

import collections
import json
import math
import os
import shlex
import shutil
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest


def test_replay_completed_pipeline(tmp_path):
    source = os.environ.get("LDM_EPINT_REPLAY")
    if not source:
        pytest.skip("set LDM_EPINT_REPLAY to a completed real run directory")
    source = Path(source)
    summary = json.loads((source / "epint-summary.json").read_text())
    run_id = summary["run_id"]
    data = tmp_path / "replay"
    source_snapshots = [f"dev_d085/{run_id}/r{i}" for i in range(2)]
    snapshots = [source_snapshots[0], f"dev_d085/{run_id}--g0/r1"]
    shutil.copytree(source / "snapshots" / snapshots[0], data / "snapshots" / snapshots[0])
    for original_snapshot, snapshot in zip(source_snapshots, snapshots, strict=True):
        original_group = Path("groups") / run_id / original_snapshot / "g0"
        group = Path("groups") / run_id / snapshot / "g0"
        shutil.copytree(source / original_group, data / group)
        close_path = data / group / "close.json"
        closed = json.loads(close_path.read_text())
        closed["snapshot_id"] = snapshot
        close_path.write_text(json.dumps(closed))
        original_episodes = Path("episodes") / run_id / original_snapshot / "g0"
        episodes = Path("episodes") / run_id / snapshot / "g0"
        for original in (source / original_episodes).glob("p*-a*"):
            target = data / episodes / original.name
            target.mkdir(parents=True)
            spec = json.loads((original / "spec.json").read_text())
            spec["snapshot"] = snapshot
            (target / "spec.json").write_text(json.dumps(spec))
            record = json.loads((original / "record.json").read_text())
            record["episode_id"] = str(episodes / original.name)
            (target / "record.json").write_text(json.dumps(record))
            submission = original / "raw/agent/submission"
            if submission.exists():
                shutil.copytree(submission, target / "raw/agent/submission")

    common = ("--case", "src/ldm_rl/cases/dev_d085/case.yaml", "--data-root", str(data), "--run-id", run_id)

    def invoke(*arguments):
        command = [sys.executable, "-m", "ldm_rl.cli", *arguments]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    for snapshot in snapshots:
        if snapshot == snapshots[1]:
            assert invoke("next-snapshot", *common, "--from-snapshot", snapshots[0])["meta"]["gp_available"]
        # The deliberately unreachable proxy proves completed episodes are reused.
        records = invoke("sample", *common, "--snapshot", snapshot, "--m", "2",
                         "--endpoint", "http://127.0.0.1:1/v1")
        assert len(records) == 2 and all(record["status"] == "ok" for record in records)
        for kind in ("qei_single", "qei_marginal"):
            rewards = invoke("reward", *common, "--snapshot", snapshot, "--type", kind)
            previous = summary[f"r{snapshots.index(snapshot)}_{kind}"]
            assert [reward["status"] for reward in rewards] == [reward["status"] for reward in previous]
            for reward, old in zip(rewards, previous, strict=True):
                if old["value"] is None:
                    assert reward["value"] is None
                else:
                    assert reward["value"] == pytest.approx(old["value"], rel=1e-8, abs=1e-12)
        result = invoke("close", *common, "--snapshot", snapshot)
        assert result["status"] == "complete" and len(result["X_t"]) == 2
    measured = invoke("reward", *common, "--snapshot", snapshots[1], "--type", "measured")
    assert [item["value"] for item in measured] == pytest.approx(
        [item["value"] for item in summary["r1_measured"]], rel=1e-8, abs=1e-12
    )
    index = [json.loads(line) for line in (data / "snapshots/index.jsonl").read_text().splitlines()]
    assert [item["snapshot_id"] for item in index] == [snapshots[1]]


def test_real_episode_pipeline():
    if os.environ.get("LDM_EPINT_REAL") != "1":
        pytest.skip("set LDM_EPINT_REAL=1 on H20 to use the teacher and scorer")
    case_path = Path("src/ldm_rl/cases/dev_d085/case.yaml")
    import yaml

    case = yaml.safe_load(case_path.read_text())
    assert case["images"]["task_image"] == "ldmrl-blackbox:d085"
    assert case["images"]["agent"] == "ldmrl-dev-agent:d085"
    assert yaml.safe_load(Path("src/ldm_rl/profile/v1/profile.yaml").read_text())["model"]["max_output_tokens"] == 32768
    run_id = "epint-" + uuid.uuid4().hex[:12]
    root = Path("/Aidata/shared/xingyulu/ldm-rl/runs") / run_id
    root.mkdir(parents=True)
    print(f"EPINT_DATA={root}", flush=True)
    gateway = subprocess.check_output([
        "docker", "network", "inspect", "bridge", "--format", "{{range .IPAM.Config}}{{.Gateway}}{{end}}"
    ], text=True).strip()
    with socket.socket() as sock:
        sock.bind(("0.0.0.0", 0))
        port = sock.getsockname()[1]
    proxy = subprocess.Popen([
        sys.executable, "-m", "ldm_rl.proxy.record_proxy", "--listen", f"0.0.0.0:{port}",
        "--upstream", "https://api.deepseek.com", "--key-file",
        "/Aidata/shared/xingyulu/ldm-rl/secrets/deepseek_api_key",
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    report = {"run_id": run_id, "steps": []}
    report_path = root / "epint-summary.json"

    def save():
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    def invoke(*arguments):
        command = [sys.executable, "-m", "ldm_rl.cli", *arguments]
        print("EPINT_COMMAND", shlex.join(command), flush=True)
        start = time.monotonic()
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        elapsed = time.monotonic() - start
        step = {"command": command[2:], "exit_code": result.returncode, "wall_sec": elapsed}
        report["steps"].append(step)
        save()
        print(f"EPINT_EXIT rc={result.returncode} wall_sec={elapsed:.3f}", flush=True)
        if result.returncode:
            private = root / "private"
            private.mkdir(exist_ok=True)
            (private / f"step-{len(report['steps'])}.stderr").write_text(result.stderr)
            pytest.fail(f"CLI failed; private diagnostics: {private}")
        return json.loads(result.stdout)

    def sample_summary(records):
        return [{"episode_id": record["episode_id"], "status": record["status"], "failure": record["failure"],
                 "usage": record["usage"],
                 "admission_reasons": dict(collections.Counter(str(x.get("reason")) for x in record["admission"]))}
                for record in records]

    try:
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                time.sleep(0.1)
        else:
            pytest.fail("recording proxy did not start")
        common = ("--case", str(case_path), "--data-root", str(root), "--run-id", run_id)
        snapshot0 = f"dev_d085/{run_id}/r0"
        snapshot1 = f"dev_d085/{run_id}--g0/r1"
        endpoint = f"http://{gateway}:{port}/v1"
        records0 = invoke("sample", *common, "--snapshot", snapshot0, "--m", "2", "--endpoint", endpoint)
        report["r0_episodes"] = sample_summary(records0)
        save()
        assert all(record["status"] == "ok" for record in records0)
        pool = {position["canonical_id"] for record in records0 for position in record["admission"]
                if position["canonical_id"] is not None and position.get("reason") is None}
        if len(pool) < case["bo"]["selector"]["k"]:
            records0 = invoke("sample", *common, "--snapshot", snapshot0, "--m", "4", "--endpoint", endpoint)
            report["r0_episodes"] = sample_summary(records0)
            save()
            assert all(record["status"] == "ok" for record in records0)
        for kind in ("qei_single", "qei_marginal"):
            rewards = invoke("reward", *common, "--snapshot", snapshot0, "--type", kind)
            report[f"r0_{kind}"] = rewards
            save()
            assert len(rewards) == len(records0)
            assert all(reward["status"] == "gp_unavailable" and reward["value"] is None for reward in rewards)
        closed0 = invoke("close", *common, "--snapshot", snapshot0)
        report["r0_close"] = closed0
        save()
        assert closed0["status"] == "complete"
        assert len(closed0["X_t"]) == 2 and all(value == "succeeded" for value in closed0["receipt_statuses"].values())
        state1 = invoke("next-snapshot", *common, "--from-snapshot", snapshot0)
        report["r1_snapshot"] = state1
        save()
        assert state1["snapshot_id"] == snapshot1 and state1["meta"]["gp_available"]
        records1 = invoke("sample", *common, "--snapshot", snapshot1, "--m", "2", "--endpoint", endpoint)
        report["r1_episodes"] = sample_summary(records1)
        save()
        assert all(record["status"] == "ok" for record in records1)
        for kind in ("qei_single", "qei_marginal"):
            rewards = invoke("reward", *common, "--snapshot", snapshot1, "--type", kind)
            report[f"r1_{kind}"] = rewards
            save()
            assert len(rewards) == 2
            assert all(reward["value"] is not None and math.isfinite(reward["value"])
                       and reward["incumbent"] is not None and reward["y_std"] is not None for reward in rewards)
        closed1 = invoke("close", *common, "--snapshot", snapshot1)
        report["r1_close"] = closed1
        save()
        assert closed1["status"] == "complete" and len(closed1["X_t"]) == 2
        assert all(value == "succeeded" for value in closed1["receipt_statuses"].values())
        rewards = invoke("reward", *common, "--snapshot", snapshot1, "--type", "measured")
        report["r1_measured"] = rewards
        close_path = root / "groups" / run_id / snapshot1 / "g0/close.json"
        closed_private = json.loads(close_path.read_text())
        assert len(closed_private["Y_t"]) == 2
        incumbent = json.loads((root / "snapshots" / snapshot1 / "private/incumbent.json").read_text())["I_t"]
        expected = math.fsum(max(value - incumbent, 0) for value in closed_private["Y_t"].values())
        actual = math.fsum(item["value"] for item in rewards if item["status"] in ("ok", "no_measurement"))
        report["conservation"] = {"expected": expected, "actual": actual, "difference": actual - expected}
        save()
        assert math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12)
        print("EPINT_SUMMARY", json.dumps(report, ensure_ascii=False), flush=True)
    finally:
        proxy.terminate()
        proxy.wait(timeout=10)


@pytest.mark.parametrize("api", ["openai-responses", "openai-completions", "anthropic-messages", "google-generative-ai"])
def test_gateway_fake_episode(api, tmp_path):
    """Run a full episode with a protocol-native scripted upstream on H20."""
    if os.environ.get("LDM_EPINT_GATEWAY") != "1":
        pytest.skip("set LDM_EPINT_GATEWAY=1 on H20")
    from types import SimpleNamespace

    import yaml

    from ldm_rl.cases.adapter import CaseAdapter
    from ldm_rl.cases.config import load_case
    from ldm_rl.episode.run_episode import run_episode
    from ldm_rl.episode.spec import EpisodeSpec, ModelEndpoint
    from ldm_rl.index import SqliteIndex
    from ldm_rl.profile import PROFILE_DIR
    from ldm_rl.providers.config import load_providers
    from ldm_rl.storage import LocalStorage

    def port():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    def ready(number):
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", number), timeout=0.2):
                    return
            except OSError:
                time.sleep(0.1)
        raise AssertionError("server did not start")

    root = tmp_path / "data"
    root.mkdir()
    host = subprocess.check_output(["docker", "network", "inspect", "bridge", "--format",
                                    "{{range .IPAM.Config}}{{.Gateway}}{{end}}"], text=True).strip()
    up_port, gateway_port = port(), port()
    gateway_url = f"http://{host}:{gateway_port}"
    script = {"turns": [
        {"function_calls": [{"name": "bash", "arguments": {"command": "echo '{\"model_weights\":[1,1,1],\"model_share\":1,\"memory\":1,\"penetration\":1,\"surface_share\":0,\"mix\":1,\"wind_power\":1,\"strat\":1,\"mix_depth\":1,\"weather\":0}' > /workspace/candidate.json"}}]},
        {"function_calls": [{"name": "submit_candidates", "arguments": {"candidates": ["candidate.json"]}}]},
        {"text": "Done."}], "compaction": {"text": "Summary."}}
    script_path = tmp_path / "script.yaml"
    script_path.write_text(yaml.safe_dump(script))
    provider_path = tmp_path / "providers.yaml"
    provider_path.write_text(yaml.safe_dump({"providers": {"fake": {"api": api, "base_url": f"http://127.0.0.1:{up_port}",
        "auth": {"scheme": "none"}, "models": {"fake": {"context_window": 262144, "max_output_tokens": 32768,
        "thinking": "high", "reasoning_visibility": "plaintext", "capabilities": {}, "pi": {"reasoning": True, "input": ["text"]}}}}}}))
    deploy = {"data_root": str(root), "providers": str(provider_path), "storage": {"backend": "local"},
              "gateway": {"listen": f"0.0.0.0:{gateway_port}", "url": gateway_url, "state_dir": str(root / "gateway")}}
    deploy_path = tmp_path / "deploy.yaml"
    deploy_path.write_text(yaml.safe_dump(deploy))
    processes = []
    try:
        processes.append(subprocess.Popen([sys.executable, "-m", "ldm_rl.testing.fake_upstream", "--api", api,
            "--listen", f"127.0.0.1:{up_port}", "--script", str(script_path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        ready(up_port)
        processes.append(subprocess.Popen([sys.executable, "-m", "ldm_rl.gateway", "--deploy", str(deploy_path)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        ready(gateway_port)
        case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
        snapshot = root / "snapshots/dev_d085/smoke/r0"
        CaseAdapter(case).r0_snapshot(snapshot)
        meta = json.loads((snapshot / "meta.json").read_text())
        meta["source_run"] = "smoke"
        (snapshot / "meta.json").write_text(json.dumps(meta))
        ctx = SimpleNamespace(data_root=root, providers=load_providers(provider_path), deploy=deploy,
                              storage=LocalStorage(root), index=SqliteIndex(root / "index.sqlite"))
        spec = EpisodeSpec("smoke", "dev_d085/smoke/r0", ModelEndpoint("fake", "fake", gateway_url), 42, "g", 0)
        record = run_episode(spec, case, PROFILE_DIR, ctx)
        assert record.status == "ok", (record.status, record.failure)
        assert (root / record.calls).stat().st_size > 0
        assert ctx.index.query("episodes", {"episode_id": record.episode_id})
    finally:
        for process in reversed(processes):
            process.terminate()
            process.wait(timeout=10)
