"""The probe reports an unsafe writable input mount and missing public data."""

import os
import subprocess
from pathlib import Path

PROBE = Path(__file__).resolve().parents[1] / "src/ldm_rl/tools/probe.sh"


def test_probe_reports_writable_inputs(tmp_path):
    (tmp_path / "state.json").write_text('{"round": 0}\n')
    result = subprocess.run(
        ["bash", str(PROBE)],
        env={**os.environ, "PROBE_INPUTS_DIR": str(tmp_path)},
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 1
    assert "bash_array=two" in result.stdout
    assert "input_listing=names (directory metadata differs between filesystems)\nstate.json\n" in result.stdout
    assert "public_read=ok" in result.stdout
    assert "inputs_write=succeeded" in result.stdout
    assert "/opt/bench/evaluate.py=" in result.stdout
    assert not list(tmp_path.glob(".ldmrl-dev-probe-*"))


def test_probe_reports_missing_public_data(tmp_path):
    result = subprocess.run(
        ["bash", str(PROBE)],
        env={**os.environ, "PROBE_INPUTS_DIR": str(tmp_path)},
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 1
    assert "public_read=failed" in result.stdout
