import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen


def test_campaign_upstream_submits_candidates(tmp_path):
    port_file = tmp_path / "port"
    server = subprocess.Popen([sys.executable, "-m", "ldm_rl.testing.fake_campaign", "--port-file", str(port_file),
                               "--data-root", str(tmp_path), "--listen", "127.0.0.1"])
    try:
        for _ in range(100):
            if port_file.exists():
                break
            assert server.poll() is None
            time.sleep(0.05)
        port = port_file.read_text()
        body = {"model": "fake", "input": [{"role": "user", "content": "Round 1 of 2"}], "tools": []}
        req = Request(f"http://127.0.0.1:{port}/v1/responses", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
        with urlopen(req, timeout=5) as response:
            payload = response.read().decode()
        assert 'submit_candidates' in payload
        assert 'c0.json' in payload and 'c1.json' in payload
    finally:
        server.terminate()
        server.wait(timeout=5)


def test_smoke_reports_missing_sidecar(tmp_path):
    docker = tmp_path / "docker"
    docker.write_text("#!/bin/sh\nexit 1\n")
    docker.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "LDM_TTS_SIDECAR_IMAGE": "absent:test"}
    result = subprocess.run(["bash", str(Path("scripts/smoke_clean.sh"))], env=env, text=True, capture_output=True)
    assert result.returncode != 0
    assert "absent:test" in result.stderr
    assert "rl/scripts/build_sidecar_image.sh" in result.stderr


def test_persistent_cache_and_service_defaults_avoid_tmpdir(tmp_path):
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    for name, expected in (
        ("build_guest.sh", "XDG_CACHE_HOME:-$HOME/.cache"),
        ("smoke_clean.sh", "XDG_CACHE_HOME:-$HOME/.cache"),
        ("run_diff_ae.sh", "XDG_CACHE_HOME:-$HOME/.cache"),
        ("dev_services.sh", "XDG_STATE_HOME:-$HOME/.local/state"),
    ):
        text = (scripts_dir / name).read_text(encoding="utf-8")
        assert expected in text, name
        assert "TMPDIR:-/tmp}/ldm-gondolin-cache" not in text, name
        assert "TMPDIR:-/tmp}/ldmrl-dev-services" not in text, name

    # Verify dev_services.sh resolves its default data directory under XDG_STATE_HOME, not TMPDIR.
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    captured = tmp_path / "docker.log"
    fake_docker = fake_bin / "docker"
    fake_docker.write_text(f"#!/bin/sh\nprintf '%s\\n' \"$*\" >> {captured}\n", encoding="utf-8")
    fake_docker.chmod(0o755)
    state_home = tmp_path / "xdg-state"
    ephemeral_tmp = tmp_path / "ephemeral-tmp"
    ephemeral_tmp.mkdir()
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "XDG_STATE_HOME": str(state_home),
        "TMPDIR": str(ephemeral_tmp),
    }
    env.pop("LDMRL_SERVICES_DIR", None)
    result = subprocess.run(["bash", str(scripts_dir / "dev_services.sh"), "start"],
                            env=env, text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
    log = captured.read_text(encoding="utf-8")
    assert f"{state_home}/ldm-rl/dev-services/pg:/var/lib/postgresql/data" in log
    assert f"{state_home}/ldm-rl/dev-services/s3:/data" in log
    assert str(ephemeral_tmp) not in log
