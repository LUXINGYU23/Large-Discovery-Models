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
    root = Path("/Aidata/shared/xingyulu/ldm-rl/runs") / f"stu-{uuid.uuid4().hex}"
    root.mkdir(parents=True)
    key_file = "/Aidata/shared/xingyulu/ldm-rl/secrets/deepseek_api_key"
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

    gateway = subprocess.check_output([
        "docker", "network", "inspect", "bridge", "--format", "{{range .IPAM.Config}}{{.Gateway}}{{end}}"
    ], text=True).strip()
    children = []

    def server(module, arguments):
        number = port()
        children.append(subprocess.Popen([sys.executable, "-m", module, "--listen", f"0.0.0.0:{number}",
                                          *arguments], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        ready(number)
        return f"http://{gateway}:{number}"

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
        teacher = server("ldm_rl.proxy.record_proxy", ["--upstream", "https://api.deepseek.com",
                                                       "--key-file", key_file])
        capture = server("ldm_rl.testing.capture_standin", ["--upstream", "https://api.deepseek.com",
                                                              "--key-file", key_file, "--store", str(store)])
        recorder = server("ldm_rl.proxy.record_proxy", ["--upstream", capture, "--key-file", str(placeholder_key)])
        for api, rounds in (("openai-responses", 3), ("openai-completions", 1)):
            run = "responses" if rounds == 3 else "chat"
            if os.environ.get("LDM_STUDENT_LINE", "all") not in ("all", run):
                continue
            args = [sys.executable, "-m", "ldm_rl.cli", "pipeline", "--cases",
                    "src/ldm_rl/cases/dev_d085/case.yaml", "--sampling", "sequential",
                    "--teacher-endpoint", teacher + "/v1", "--student-endpoint", capture + "/v1",
                    "--student-recording-endpoint", recorder + "/v1", "--capture-store-path", str(store),
                    "--student-api", api, "--student-rounds", str(rounds), "--data-root", str(root),
                    "--run-id", run, "--reward", "all", "--m", "4", "--max-parallel",
                    os.environ.get("LDM_STUDENT_PARALLEL", "2"),
                    "--train-cmd", f"{sys.executable} {trainer}"]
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
            for record in records:
                capture_info = record.get("capture")
                if not capture_info:
                    continue
                for line in Path(record["calls"]).read_text().splitlines():
                    row = json.loads(line)
                    assert row["rollout_id"] == capture_info["session_id"]
                    assert Path(row["request_path"]).read_bytes() == (
                        Path(capture_info["store_path"]) / f'{row["seq"]}.request.json').read_bytes()
                    assert Path(row["response_path"]).read_bytes() == (
                        Path(capture_info["store_path"]) / f'{row["seq"]}.response.bin').read_bytes()
    finally:
        for child in reversed(children):
            child.terminate()
            child.wait(timeout=10)
