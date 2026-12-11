"""Opt-in H20 real Episode -> scorer -> reward -> next snapshot exercise."""

import json
import math
import os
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
        pytest.skip("set LDM_EPINT_REPLAY to a completed gateway run data root")
    source = Path(source)
    data = tmp_path / "replay"
    shutil.copytree(source, data)
    import yaml

    if (data / "epint-summary.json").exists():
        summary = json.loads((data / "epint-summary.json").read_text())
        source_deploy = data / "deploy.yaml"
        source_providers = data / "providers.yaml"
    else:
        run_id = next((data / "episodes").iterdir()).name
        summary = {"run_id": run_id, "rewards": {}}
        source_deploy = data / "onboarding" / run_id / "deploy.yaml"
        source_providers = data / "onboarding" / run_id / "providers.yaml"
    deploy = yaml.safe_load(source_deploy.read_text())
    deploy["data_root"] = str(data)
    deploy["providers"] = str(source_providers)
    deploy["database"] = {"url": f"sqlite:///{data}/index/ldmrl.sqlite"}
    deploy["gateway"]["state_dir"] = str(data / "gateway")
    deploy_path = data / "deploy.yaml"
    deploy_path.write_text(yaml.safe_dump(deploy))
    if not summary["rewards"]:
        for group in (data / "groups" / summary["run_id"]).rglob("group.json"):
            snapshot = group.parent.relative_to(data / "groups" / summary["run_id"]).as_posix().rsplit("/", 1)[0]
            result = subprocess.run([sys.executable, "-m", "ldm_rl.cli", "reward", "--deploy", str(deploy_path),
                "--case", "src/ldm_rl/cases/dev_d085/case.yaml", "--run-id", summary["run_id"],
                "--snapshot", snapshot, "--type", "qei_single"], capture_output=True, text=True, check=False)
            assert result.returncode == 0, result.stderr
            summary["rewards"][snapshot] = {"qei_single": json.loads(result.stdout)}
    assert summary["rewards"]
    paths = sorted((data / "episodes" / summary["run_id"]).rglob("calls.jsonl"))
    assert paths
    before = {path.relative_to(data).as_posix(): [json.loads(line) for line in path.read_text().splitlines()]
              for path in paths}
    command = [sys.executable, "-m", "ldm_rl.cli", "rebuild-calls", "--deploy", str(deploy_path),
               str(data / "episodes" / summary["run_id"])]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["episodes"] == len(paths)
    for relative, rows in before.items():
        rebuilt = [json.loads(line) for line in (data / relative).read_text().splitlines()]
        assert rebuilt == rows
    result = subprocess.run([sys.executable, "-m", "ldm_rl.cli", "index", "rebuild", "--deploy", str(deploy_path),
                             "--run-id", summary["run_id"]], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    for snapshot, expected in summary["rewards"].items():
        for kind, prior in expected.items():
            result = subprocess.run([sys.executable, "-m", "ldm_rl.cli", "reward", "--deploy", str(deploy_path),
                "--case", "src/ldm_rl/cases/dev_d085/case.yaml", "--run-id", summary["run_id"],
                "--snapshot", snapshot, "--type", kind], capture_output=True, text=True, check=False)
            assert result.returncode == 0, result.stderr
            assert json.loads(result.stdout) == prior


def test_real_episode_pipeline(tmp_path):
    if os.environ.get("LDM_EPINT_REAL") != "1":
        pytest.skip("set LDM_EPINT_REAL=1 on H20 to use the teacher and scorer")
    raw_key_file = os.environ.get("LDM_RL_DEEPSEEK_KEY_FILE") or os.environ.get("LDMRL_DEEPSEEK_KEY_FILE")
    key_file = Path(raw_key_file) if raw_key_file else None
    if key_file is None or not key_file.is_file():
        pytest.skip("set LDM_RL_DEEPSEEK_KEY_FILE to a readable DeepSeek API key file")
    import yaml

    case_path = Path("src/ldm_rl/cases/dev_d085/case.yaml").resolve()
    case = yaml.safe_load(case_path.read_text())
    assert case["images"]["task_image"] == "ldmrl-blackbox:d085"
    run_id = "epint-" + uuid.uuid4().hex[:12]
    runs_root = os.environ.get("LDM_RL_E2E_RUNS_ROOT")
    root = (Path(runs_root) if runs_root else tmp_path / "runs") / run_id
    root.mkdir(parents=True)
    print(f"EPINT_DATA={root}", flush=True)
    host = subprocess.check_output(["docker", "network", "inspect", "bridge", "--format",
                                    "{{range .IPAM.Config}}{{.Gateway}}{{end}}"], text=True).strip()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    model = {"context_window": 262144, "max_output_tokens": 32768, "thinking": "high",
             "reasoning_visibility": "plaintext", "capabilities": {},
             "pi": {"reasoning": True, "input": ["text"], "compat": {"supportsStrictMode": True}}}
    providers = {"providers": {"teacher": {"api": "openai-responses", "base_url": "https://api.deepseek.com/v1",
        "auth": {"scheme": "bearer", "key_file": str(key_file)},
        "models": {"deepseek-v4-flash": model}}}}
    (root / "providers.yaml").write_text(yaml.safe_dump(providers))
    deploy = {"data_root": str(root), "providers": str(root / "providers.yaml"), "storage": {"backend": "local"},
              "database": {"url": "sqlite:///{data_root}/index/ldmrl.sqlite"},
              "gateway": {"listen": f"0.0.0.0:{port}", "url": f"http://{host}:{port}",
                          "state_dir": str(root / "gateway")},
              "scheduler": {"slots": {"episode": 1, "campaign": 1, "scorer": 1}, "duty_cycle": 1.0,
                            "lease_sec": 120, "heartbeat_sec": 30, "retry_backoff_sec": 1, "throttle_ratio": 0.2},
              "tts": {}, "verify": {"real_providers": ["teacher/deepseek-v4-flash"]}}
    deploy_path = root / "deploy.yaml"
    deploy_path.write_text(yaml.safe_dump(deploy))
    gateway = subprocess.Popen([sys.executable, "-m", "ldm_rl.gateway", "--deploy", str(deploy_path)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    report = {"run_id": run_id, "steps": [], "rewards": {}}

    def invoke(*args):
        command = [sys.executable, "-m", "ldm_rl.cli", *map(str, args)]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        report["steps"].append({"command": command[2:], "exit_code": result.returncode})
        (root / "epint-summary.json").write_text(json.dumps(report, indent=2))
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    try:
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                time.sleep(0.1)
        else:
            pytest.fail("gateway did not start")
        common = ("--deploy", deploy_path, "--case", case_path, "--run-id", run_id)
        snapshot = f"dev_d085/{run_id}/r0"
        for round_index in range(2):
            records = invoke("sample", *common, "--snapshot", snapshot, "--m", "4",
                             "--model-ref", "teacher/deepseek-v4-flash")
            assert len(records) == 4 and all(record["status"] == "ok" for record in records)
            report["rewards"][snapshot] = {}
            for kind in ("qei_single", "qei_marginal"):
                report["rewards"][snapshot][kind] = invoke("reward", *common, "--snapshot", snapshot, "--type", kind)
            closed = invoke("close", *common, "--snapshot", snapshot)
            assert closed["status"] == "complete" and len(closed["X_t"]) == 2
            if round_index == 0:
                next_state = invoke("next-snapshot", *common, "--from-snapshot", snapshot)
                assert next_state["meta"]["gp_available"]
                snapshot = next_state["snapshot_id"]
            else:
                measured = invoke("reward", *common, "--snapshot", snapshot, "--type", "measured")
                report["rewards"][snapshot]["measured"] = measured
                closed_private = json.loads((root / "groups" / run_id / snapshot / "g0/close.json").read_text())
                incumbent = json.loads((root / "snapshots" / snapshot / "private/incumbent.json").read_text())["I_t"]
                expected = math.fsum(max(value - incumbent, 0) for value in closed_private["Y_t"].values())
                actual = math.fsum(item["value"] for item in measured if item["status"] in ("ok", "no_measurement"))
                assert math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12)
            (root / "epint-summary.json").write_text(json.dumps(report, indent=2))
        print("EPINT_SUMMARY", json.dumps(report), flush=True)
    finally:
        totals = {key: 0 for key in ("calls", "attempts", "input_tokens", "output_tokens", "cached_tokens", "total_tokens")}
        for path in (root / "episodes").rglob("record.json"):
            usage = json.loads(path.read_text()).get("usage", {})
            for key in totals:
                totals[key] += usage.get(key, 0) or 0
        totals["gateway_attempts"] = sum(len(path.read_text().splitlines()) for path in
                                         (root / "episodes").rglob("raw/proxy/attempts.jsonl"))
        print("EPINT_USAGE", json.dumps(totals), flush=True)
        gateway.terminate()
        gateway.wait(timeout=10)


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
