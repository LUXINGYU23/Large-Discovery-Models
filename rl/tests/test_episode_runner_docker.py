"""Opt-in H20 real Docker regression for Harbor vs SandboxEpisodeRunner."""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.config import load_case
from ldm_rl.episode.run_episode import run_episode
from ldm_rl.episode.spec import EpisodeSpec, ModelEndpoint, episode_dir
from ldm_rl.index import SqliteIndex
from ldm_rl.profile import PROFILE_DIR
from ldm_rl.providers.config import load_providers
from ldm_rl.sandbox.config import Execution
from ldm_rl.storage import LocalStorage
from ldm_rl.tools.diff_requests import diff_requests

CANDIDATE = {
    "model_weights": [1, 1, 1],
    "model_share": 1,
    "memory": 1,
    "penetration": 1,
    "surface_share": 0,
    "mix": 1,
    "wind_power": 1,
    "strat": 1,
    "mix_depth": 1,
    "weather": 0,
}


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_port(port: int) -> None:
    for _ in range(100):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.1)
    raise AssertionError(f"server on port {port} did not start")


def _running_ldmsb_containers() -> set[str]:
    result = subprocess.run(
        ["docker", "ps", "-aq", "--filter", "name=^ldmsb-"],
        capture_output=True, text=True, check=True,
    )
    return {line.strip() for line in result.stdout.splitlines() if line.strip()}


@pytest.mark.skipif(
    os.environ.get("LDM_EPISODE_DOCKER_REGRESSION") != "1",
    reason="set LDM_EPISODE_DOCKER_REGRESSION=1 on H20 for real Docker episode regression",
)
def test_harbor_and_sandbox_docker_regression_and_first_request_diff(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    host = subprocess.check_output(
        ["docker", "network", "inspect", "bridge", "--format", "{{range .IPAM.Config}}{{.Gateway}}{{end}}"],
        text=True,
    ).strip()
    up_port, gateway_port = _free_port(), _free_port()
    gateway_url = f"http://{host}:{gateway_port}"
    api = "openai-responses"

    # Script writes a denied file into /workspace/inputs (must fail), writes candidate.json, and submits.
    script = {
        "turns": [
            {
                "function_calls": [{
                    "name": "bash",
                    "arguments": {
                        "command": (
                            "if (echo no > /workspace/inputs/denied) 2>/dev/null; then "
                            "echo INPUTS_WRITABLE; else echo INPUTS_READONLY; fi; "
                            f"printf '%s' '{json.dumps(CANDIDATE)}' > /workspace/candidate.json"
                        )
                    },
                }]
            },
            {"function_calls": [{"name": "submit_candidates", "arguments": {"candidates": ["candidate.json"]}}]},
            {"text": "Done."},
        ],
        "compaction": {"text": "Summary."},
    }
    script_path = tmp_path / "script.yaml"
    script_path.write_text(yaml.safe_dump(script))

    model_cfg = {
        "context_window": 262144,
        "max_output_tokens": 32768,
        "thinking": "high",
        "reasoning_visibility": "plaintext",
        "capabilities": {},
        "pi": {"reasoning": True, "input": ["text"], "compat": {"supportsStrictMode": True}},
    }
    provider_path = tmp_path / "providers.yaml"
    provider_path.write_text(yaml.safe_dump({
        "providers": {
            f"fake{i}": {
                "api": api,
                "base_url": f"http://127.0.0.1:{up_port}/ep{i}",
                "auth": {"scheme": "none"},
                "models": {"fake": model_cfg},
            }
            for i in range(3)
        }
    }))

    deploy = {
        "data_root": str(root),
        "providers": str(provider_path),
        "storage": {"backend": "local"},
        "gateway": {"listen": f"0.0.0.0:{gateway_port}", "url": gateway_url, "state_dir": str(root / "gateway")},
        "sandbox": {
            "providers": {
                "docker_caps": {"type": "docker", "caps": ["SYS_ADMIN"], "network": "bridge"},
                "docker_plain": {"type": "docker", "network": "bridge"},
            },
            "profiles": {
                "docker-bind": {
                    "provider": "docker_caps",
                    "cpu": 2,
                    "memory": "4Gi",
                    "layout": {"user": "root", "readonly": "bind_mount", "egress": "open"},
                },
                "docker-perm": {
                    "provider": "docker_plain",
                    "cpu": 2,
                    "memory": "4Gi",
                    "layout": {"user": "ldmagent", "readonly": "permissions", "egress": "open"},
                },
            },
            "runtime": {"pi": {"mode": "image"}},
        },
    }
    deploy_path = tmp_path / "deploy.yaml"
    deploy_path.write_text(yaml.safe_dump(deploy))

    before_containers = _running_ldmsb_containers()
    processes = []
    try:
        processes.append(subprocess.Popen(
            [sys.executable, "-m", "ldm_rl.testing.fake_upstream", "--api", api,
             "--listen", f"127.0.0.1:{up_port}", "--script", str(script_path)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ))
        _wait_port(up_port)
        processes.append(subprocess.Popen(
            [sys.executable, "-m", "ldm_rl.gateway", "--deploy", str(deploy_path)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ))
        _wait_port(gateway_port)

        case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
        snapshot = root / "snapshots/dev_d085/reg/r0"
        CaseAdapter(case).r0_snapshot(snapshot)
        meta = json.loads((snapshot / "meta.json").read_text())
        meta["source_run"] = "reg"
        (snapshot / "meta.json").write_text(json.dumps(meta))

        providers = load_providers(provider_path)
        storage = LocalStorage(root)
        index = SqliteIndex(root / "index.sqlite")

        # 1. Harbor episode
        harbor_ctx = SimpleNamespace(
            data_root=root, providers=providers, deploy=deploy, gateway_url=gateway_url,
            storage=storage, index=index, execution=Execution(episode="harbor"),
        )
        harbor_spec = EpisodeSpec("reg", "dev_d085/reg/r0", ModelEndpoint("fake0", "fake", gateway_url), 42, "g", 0)
        harbor_rec = run_episode(harbor_spec, case, PROFILE_DIR, harbor_ctx)
        assert harbor_rec.status == "ok", (harbor_rec.status, harbor_rec.failure)
        assert harbor_rec.execution == {"runner": "harbor", "environment": None}
        harbor_dir = episode_dir(root, harbor_spec)
        assert (harbor_dir / "raw/exec.json").is_file()
        assert (root / harbor_rec.calls).stat().st_size > 0
        harbor_req1 = harbor_dir / "raw/proxy/1.request.json"
        assert harbor_req1.is_file()

        # 2. SandboxEpisodeRunner over DockerSandbox: bind_mount/root and permissions/ldmagent
        for path_idx, profile_name in ((1, "docker-bind"), (2, "docker-perm")):
            sb_ctx = SimpleNamespace(
                data_root=root, providers=providers, deploy=deploy, gateway_url=gateway_url,
                storage=storage, index=index,
                execution=Execution(episode="sandbox", profile=profile_name),
            )
            sb_spec = EpisodeSpec(
                "reg", "dev_d085/reg/r0", ModelEndpoint(f"fake{path_idx}", "fake", gateway_url), 42, "g", path_idx
            )
            sb_rec = run_episode(sb_spec, case, PROFILE_DIR, sb_ctx)
            sb_dir = episode_dir(root, sb_spec)
            if sb_rec.status != "ok":
                pi_txt = (sb_dir / "raw/agent/pi.txt").read_text(errors="replace") if (sb_dir / "raw/agent/pi.txt").is_file() else "<no pi.txt>"
                exec_txt = (sb_dir / "raw/exec.json").read_text(errors="replace") if (sb_dir / "raw/exec.json").is_file() else "<no exec.json>"
                proxy_files = sorted(p.name for p in (sb_dir / "raw/proxy").iterdir()) if (sb_dir / "raw/proxy").is_dir() else []
                pytest.fail(f"{profile_name}: status={sb_rec.status} failure={sb_rec.failure}\nexec={exec_txt}\nproxy={proxy_files}\npi.txt=\n{pi_txt}")
            assert sb_rec.submission == ["candidate.json"]
            assert sb_rec.versions["pi_version"] == "0.85.1"
            assert sb_rec.execution["runner"] == "sandbox"
            assert sb_rec.execution["environment"]["image"] == case.images["agent"]
            assert (root / sb_rec.calls).stat().st_size > 0

            assert (sb_dir / "raw/exec.json").is_file()
            # Verify /workspace/inputs was read-only in the second request's tool output.
            req2 = json.loads((sb_dir / "raw/proxy/2.request.json").read_text())
            tool_outputs = [
                str(item.get("output", ""))
                for item in req2.get("input", [])
                if item.get("type") == "function_call_output"
            ]
            assert any(
                "INPUTS_READONLY" in text and "INPUTS_WRITABLE" not in text for text in tool_outputs
            ), tool_outputs

            # 3. First request diff vs Harbor MUST be 0 outside whitelist.
            sb_req1 = sb_dir / "raw/proxy/1.request.json"
            report = diff_requests(harbor_req1, sb_req1, mode="first", api=api)
            assert report.ok, f"{profile_name} first-request diff:\n{report}"
            print(f"FIRST_REQUEST_DIFF[{profile_name}]: {report}", flush=True)

            # Verify idempotent resume preserves execution field.
            resumed = run_episode(sb_spec, case, PROFILE_DIR, sb_ctx)
            assert resumed == sb_rec

        # No leaked ldmsb- containers.
        assert _running_ldmsb_containers() == before_containers
    finally:
        for process in reversed(processes):
            process.terminate()
            process.wait(timeout=10)
