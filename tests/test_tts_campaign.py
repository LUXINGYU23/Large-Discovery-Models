"""H20 fake-model smoke for the complete teacher campaign."""

import json
import os
import socket
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from ldm_rl.cases.config import load_case
from ldm_rl.profile import load_profile
from ldm_rl.tts.campaign import run_tts_campaign
from ldm_rl.tts.export_tts_tree import export_tts_tree


@pytest.mark.skipif(os.environ.get("LDM_TTS_INTEGRATION") != "1", reason="H20 sidecar integration only")
def test_one_round_fake_model(tmp_path, monkeypatch):
    case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
    case = replace(case, candidate={**case.candidate, "submit_max": 2},
                   bo={**case.bo, "selector": {**case.bo["selector"], "k": 1}},
                   campaign={**case.campaign, "rounds": 1})
    profile = load_profile()
    profile["limits"]["wall_time_sec"] = 120
    profile["nudge"]["max"] = 0
    candidate = {"model_weights": [1, 1, 1], "model_share": 1, "memory": 1, "penetration": 1,
                 "surface_share": 0, "mix": 1, "wind_power": 1, "strat": 1,
                 "mix_depth": 1, "weather": 0}
    turn = {"function_calls": [
        {"name": "write", "arguments": {"path": "candidate.json", "content": json.dumps(candidate)}},
        {"name": "submit_candidates", "arguments": {"candidates": ["candidate.json"]}},
    ]}
    script = {"turns": [{"function_calls": [{"name": "submit_research", "arguments": {"brief": "Start."}}]},
                        *[turn for _ in range(4)]]}
    script_path = tmp_path / "fake.yaml"
    script_path.write_text(yaml.safe_dump(script))
    key = tmp_path / "key"
    key.write_text("fake-key")
    monkeypatch.setenv("LDM_TTS_KEY_FILE", str(key))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    process = subprocess.Popen([sys.executable, "-m", "ldm_rl.testing.fake_model", "--listen",
                                f"127.0.0.1:{port}", "--script", str(script_path)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                time.sleep(0.1)
        endpoint = SimpleNamespace(base_url=f"http://localhost:{port}/v1", model="fake", api="openai-responses")
        run = tmp_path / "run"
        result = run_tts_campaign(case, profile, endpoint, run)
        assert result.engine.state.next_round == 1
        leaves = json.loads((run / "harness/branches/round_0001/leaves.json").read_text())["leaves"]
        assert len(leaves) == 4 and all(item["status"] == "ok" for item in leaves)
        assert len(result.engine.state.observations) == 1
        export_tts_tree(run, tmp_path / "tables")
        assert len((tmp_path / "tables/leaves.jsonl").read_text().splitlines()) == 4
    finally:
        process.terminate()
        process.wait(timeout=10)
