"""Opt-in H20 student integration; the capture endpoint is only a Y2/Y3 stand-in."""

import json
import os
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest


@pytest.mark.skipif(os.environ.get("LDM_STUDENT_DS") != "real", reason="opt-in H20 DeepSeek integration")
def test_student_pipeline(tmp_path):
    key_file = os.environ.get("LDM_RL_DEEPSEEK_KEY_FILE")
    if not key_file:
        pytest.skip("LDM_RL_DEEPSEEK_KEY_FILE is required for real DeepSeek integration")
    runs_root = os.environ.get("LDM_RL_RUNS_ROOT")
    root = (Path(runs_root) if runs_root else tmp_path / "runs") / f"stu-{uuid.uuid4().hex}"
    root.mkdir(parents=True)
    store = root / "capture"
    print(f"STUDENT_DATA={root}", flush=True)

    def port():
        with socket.socket() as sock:
            sock.bind(("0.0.0.0", 0))
            return sock.getsockname()[1]

    def ready(number):
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", number), timeout=0.2):
                    return
            except OSError:
                time.sleep(0.1)
        raise RuntimeError(f"server did not start on port {number}")

    from urllib.request import ProxyHandler, Request, build_opener

    import yaml

    host = subprocess.check_output([
        "docker", "network", "inspect", "bridge", "--format", "{{range .IPAM.Config}}{{.Gateway}}{{end}}"
    ], text=True).strip()
    capture_port, gateway_port = port(), port()
    gateway_url = f"http://{host}:{gateway_port}"
    local_gateway = f"http://127.0.0.1:{gateway_port}"
    children = []
    model = {"context_window": 262144, "max_output_tokens": 32768, "thinking": "high",
             "reasoning_visibility": "plaintext", "capabilities": {},
             "pi": {"reasoning": True, "input": ["text"], "compat": {"supportsStrictMode": True}}}
    providers = {"teacher": {"api": "openai-responses", "base_url": "https://api.deepseek.com/v1",
                             "auth": {"scheme": "bearer", "key_file": key_file},
                             "models": {"deepseek-v4-flash": model}},
                 "relay": {"api": "openai-responses", "base_url": "https://api.deepseek.com",
                           "auth": {"scheme": "bearer", "key_file": key_file},
                           "models": {"deepseek-v4-flash": model}}}
    for provider, api in (("student-responses", "openai-responses"), ("student-chat", "openai-completions")):
        providers[provider] = {"api": api, "base_url": f"http://127.0.0.1:{capture_port}/v1",
                               "auth": {"scheme": "session"}, "retry": {"max": 0},
                               "models": {"deepseek-v4-flash": model}}
    config_path = tmp_path / "providers.yaml"
    config_path.write_text(yaml.safe_dump({"providers": providers}))
    deploy = {"data_root": str(root), "providers": str(config_path), "storage": {"backend": "local"},
              "database": {"url": "sqlite:///{data_root}/index/ldmrl.sqlite"},
              "gateway": {"listen": f"0.0.0.0:{gateway_port}", "url": gateway_url,
                          "state_dir": str(root / "gateway")},
              "scheduler": {"slots": {"episode": int(os.environ.get("LDM_STUDENT_PARALLEL", "1")),
                                      "campaign": 1, "scorer": 1},
                            "duty_cycle": 1.0, "lease_sec": 120, "heartbeat_sec": 30,
                            "retry_backoff_sec": 1, "throttle_ratio": 0.2},
              "tts": {}, "verify": {"real_providers": ["teacher/deepseek-v4-flash"]}}
    deploy_path = tmp_path / "deploy.yaml"
    deploy_path.write_text(yaml.safe_dump(deploy))
    trainer = tmp_path / "trainer.py"
    placeholder_key = tmp_path / "placeholder-key"
    placeholder_key.write_text("unused")
    trainer.write_text('''import json, os
from pathlib import Path
rewards = Path(os.environ["LDM_RL_REWARDS"])
episodes = Path(os.environ["LDM_RL_EPISODES"])
snapshots = json.loads(os.environ["LDM_RL_SNAPSHOTS"])
assert rewards.is_file() and episodes.is_dir() and snapshots
print(json.dumps({"rewards": str(rewards), "episodes": str(episodes), "snapshots": snapshots}))
''')
    try:
        children.append(subprocess.Popen([sys.executable, "-m", "ldm_rl.testing.capture_standin", "--listen",
            f"127.0.0.1:{capture_port}", "--upstream", local_gateway + "/r/capture-relay",
            "--key-file", str(placeholder_key), "--store", str(store)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        ready(capture_port)
        children.append(subprocess.Popen([sys.executable, "-m", "ldm_rl.gateway", "--deploy", str(deploy_path)],
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        ready(gateway_port)
        route = {"route": "capture-relay", "provider": "relay", "model": "deepseek-v4-flash",
                 "record_prefix": "gateway/capture-relay", "record": "index", "output_cap": None,
                 "tags": {"run_id": "capture-relay", "kind": "episode", "task_id": "capture-relay"}}
        request = Request(local_gateway + "/_routes", data=json.dumps(route).encode(),
                          headers={"Content-Type": "application/json"})
        with build_opener(ProxyHandler({})).open(request) as response:
            assert response.status == 201
        for api, rounds in (("openai-responses", 3), ("openai-completions", 1)):
            run = "responses" if rounds == 3 else "chat"
            if os.environ.get("LDM_STUDENT_LINE", "all") not in ("all", run):
                continue
            student = "student-responses" if api == "openai-responses" else "student-chat"
            args = [sys.executable, "-m", "ldm_rl.cli", "pipeline", "--deploy", str(deploy_path), "--cases",
                    "src/ldm_rl/cases/dev_d085/case.yaml", "--sampling", "sequential",
                    "--teacher", "teacher/deepseek-v4-flash", "--student", student + "/deepseek-v4-flash",
                    "--capture-store-path", str(store), "--student-rounds", str(rounds),
                    "--run-id", run, "--reward", "all", "--m", "4", "--train-cmd", f"{sys.executable} {trainer}"]
            for stage in (None, "campaign", "export", "sample", "reward", "train"):
                before = (len(list((root / "episodes" / run).rglob("*.request.json"))),
                          len(list((root / "groups" / run).rglob("close.json"))))
                completed = subprocess.run(args + (["--from-stage", stage] if stage else []), check=False)
                after = (len(list((root / "episodes" / run).rglob("*.request.json"))),
                         len(list((root / "groups" / run).rglob("close.json"))))
                print(f"STUDENT_STAGE api={api} from={stage} rc={completed.returncode} before={before} after={after}",
                      flush=True)
                assert completed.returncode == 0
                if stage:
                    assert before == after
            records = [json.loads(p.read_text()) for p in (root / "episodes" / run).rglob("record.json")]
            captured = [record for record in records if record.get("capture")]
            assert captured
            for record in captured:
                capture_info = record["capture"]
                call_lines = (root / record["calls"]).read_text().splitlines()
                assert call_lines
                for line in call_lines:
                    row = json.loads(line)
                    assert row["rollout_id"] == capture_info["session_id"]
                    assert (root / row["request_path"]).read_bytes() == (
                        Path(capture_info["store_path"]) / f'{row["seq"]}.request.json').read_bytes()
                    assert (root / row["response_path"]).read_bytes() == (
                        Path(capture_info["store_path"]) / f'{row["seq"]}.response.bin').read_bytes()
    finally:
        totals = {key: 0 for key in ("calls", "attempts", "input_tokens", "output_tokens", "cached_tokens", "total_tokens")}
        for path in (root / "episodes").rglob("record.json"):
            usage = json.loads(path.read_text()).get("usage", {})
            for key in totals:
                totals[key] += usage.get(key, 0) or 0
        totals["gateway_attempts"] = sum(len(path.read_text().splitlines()) for path in
                                         (root / "episodes").rglob("raw/proxy/attempts.jsonl"))
        print("STUDENT_USAGE", json.dumps(totals), flush=True)
        for child in reversed(children):
            child.terminate()
            child.wait(timeout=10)


@pytest.mark.skipif(os.environ.get("LDM_EPINT_REAL_GATEWAY") != "1", reason="opt-in H20 DeepSeek gateway integration")
def test_gateway_real_and_capture(tmp_path):
    import concurrent.futures
    import shutil
    from types import SimpleNamespace

    import yaml

    from ldm_rl.cases.config import load_case
    from ldm_rl.episode.run_episode import run_episode
    from ldm_rl.episode.spec import EpisodeSpec, ModelEndpoint, episode_dir
    from ldm_rl.index import SqliteIndex
    from ldm_rl.profile import PROFILE_DIR
    from ldm_rl.providers.config import load_providers
    from ldm_rl.storage import LocalStorage
    from ldm_rl.tools.diff_requests import diff_requests

    key_file = os.environ.get("LDM_RL_DEEPSEEK_KEY_FILE")
    baseline_env = os.environ.get("LDM_EPINT_BASELINE")
    if not key_file or not baseline_env:
        pytest.skip("LDM_RL_DEEPSEEK_KEY_FILE and LDM_EPINT_BASELINE are required for real DeepSeek gateway integration")
    baseline = Path(baseline_env)
    runs_root = os.environ.get("LDM_RL_RUNS_ROOT")
    root = (Path(runs_root) if runs_root else tmp_path / "runs") / f"epint-gateway-{uuid.uuid4().hex[:12]}"
    root.mkdir(parents=True)
    print(f"EPINT_DATA={root}", flush=True)
    snapshot = "dev_d085/smoke/r0"
    source_snapshot = next((baseline / "snapshots" / "dev_d085").glob("*/r0"))
    shutil.copytree(source_snapshot, root / "snapshots" / snapshot)
    old_request = next((baseline / "episodes").rglob("1.request.json"))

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

    host = subprocess.check_output(["docker", "network", "inspect", "bridge", "--format",
                                    "{{range .IPAM.Config}}{{.Gateway}}{{end}}"], text=True).strip()
    capture_port, gateway_port = port(), port()
    gateway_url = f"http://{host}:{gateway_port}"
    model = {"context_window": 262144, "max_output_tokens": 32768, "thinking": "high",
             "reasoning_visibility": "plaintext", "capabilities": {},
             "pi": {"reasoning": True, "input": ["text"], "compat": {"supportsStrictMode": True},
                    "thinking_level_map": {"off": "none", "minimal": "minimal", "low": "low", "medium": "medium",
                                           "high": "high", "xhigh": "xhigh", "max": "max"}}}
    provider_path = tmp_path / "providers.yaml"
    provider_path.write_text(yaml.safe_dump({"providers": {
        "teacher": {"api": "openai-responses", "base_url": "https://api.deepseek.com/v1",
                    "auth": {"scheme": "bearer", "key_file": key_file}, "models": {"deepseek-v4-flash": model}},
        "relay": {"api": "openai-responses", "base_url": "https://api.deepseek.com",
                  "auth": {"scheme": "bearer", "key_file": key_file}, "models": {"deepseek-v4-flash": model}},
        "student": {"api": "openai-responses", "base_url": f"http://127.0.0.1:{capture_port}/v1",
                    "auth": {"scheme": "session"}, "retry": {"max": 0}, "models": {"deepseek-v4-flash": model}},
    }}))
    deploy = {"data_root": str(root), "providers": str(provider_path), "storage": {"backend": "local"},
              "gateway": {"listen": f"0.0.0.0:{gateway_port}", "url": gateway_url, "state_dir": str(root / "gateway")}}
    deploy_path = tmp_path / "deploy.yaml"
    deploy_path.write_text(yaml.safe_dump(deploy))
    from urllib.request import ProxyHandler, Request, build_opener

    placeholder_key = tmp_path / "placeholder-key"
    placeholder_key.write_text("unused")
    children = []
    try:
        children.append(subprocess.Popen([sys.executable, "-m", "ldm_rl.testing.capture_standin", "--listen",
            f"127.0.0.1:{capture_port}", "--upstream", f"http://127.0.0.1:{gateway_port}/r/capture-relay",
            "--key-file", str(placeholder_key),
            "--store", str(root / "capture")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        ready(capture_port)
        children.append(subprocess.Popen([sys.executable, "-m", "ldm_rl.gateway", "--deploy", str(deploy_path)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        ready(gateway_port)
        route = {"route": "capture-relay", "provider": "relay", "model": "deepseek-v4-flash",
                 "record_prefix": "gateway/capture-relay", "record": "index", "output_cap": None,
                 "tags": {"run_id": "capture-relay", "kind": "episode", "task_id": "capture-relay"}}
        request = Request(f"http://127.0.0.1:{gateway_port}/_routes", data=json.dumps(route).encode(),
                          headers={"Content-Type": "application/json"})
        with build_opener(ProxyHandler({})).open(request) as response:
            assert response.status == 201
        ctx = SimpleNamespace(data_root=root, providers=load_providers(provider_path), deploy=deploy,
                              storage=LocalStorage(root), index=SqliteIndex(root / "index.sqlite"))
        case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
        for provider in ("teacher", "student"):
            endpoint = ModelEndpoint(provider, "deepseek-v4-flash", gateway_url,
                                     capture_store_path=str(root / "capture") if provider == "student" else None)
            specs = [EpisodeSpec("real", snapshot, endpoint, 42 + i, provider, i,
                                 rollout_id=f"{provider}-{i}" if provider == "student" else None) for i in range(2)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                records = list(pool.map(lambda spec: run_episode(spec, case, PROFILE_DIR, ctx), specs))
            for spec, record in zip(specs, records, strict=True):
                print(f"EPINT_REAL {provider} {record.status}/{record.failure} usage={record.usage}", flush=True)
                assert record.status in ("ok", "policy_failure", "infra_failure")
                proxy = episode_dir(root, spec) / "raw/proxy"
                if provider == "teacher":
                    report = diff_requests(old_request, proxy / "1.request.json", mode="first")
                    assert report.ok, str(report)
                else:
                    store = Path(record.capture["store_path"])
                    requests = list(proxy.glob("*.request.json"))
                    assert requests
                    for request in requests:
                        assert request.read_bytes() == (store / request.name).read_bytes()
                        response = request.with_name(request.name.replace(".request.json", ".response.bin"))
                        assert response.read_bytes() == (store / response.name).read_bytes()
    finally:
        totals = {key: 0 for key in ("calls", "attempts", "input_tokens", "output_tokens", "cached_tokens", "total_tokens")}
        for path in (root / "episodes").rglob("record.json"):
            usage = json.loads(path.read_text()).get("usage", {})
            for key in totals:
                totals[key] += usage.get(key, 0) or 0
        totals["gateway_attempts"] = sum(len(path.read_text().splitlines()) for path in
                                         (root / "episodes").rglob("raw/proxy/attempts.jsonl"))
        print("EPINT_GATEWAY_USAGE", json.dumps(totals), flush=True)
        for child in reversed(children):
            child.terminate()
            child.wait(timeout=10)
