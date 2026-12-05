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
