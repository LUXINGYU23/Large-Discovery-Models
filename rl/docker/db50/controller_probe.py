#!/usr/bin/env python3
"""Check optional DB50 case configurations and an embedded Delta CLI."""
import argparse
import importlib.util
import json
import subprocess
from pathlib import Path

MIN_TIMEOUTS = {"D791": 600, "D792": 600, "D794": 420, "D802": 420}
def verify_cases(case_root, manifest_path, load_case):
    if not case_root.exists():
        return
    tasks, files = json.loads(manifest_path.read_text(encoding="utf-8"))["tasks"], {p.parent.name: p for p in case_root.glob("D[0-9][0-9][0-9]/case.yaml")}
    if len(tasks) != 50 or set(files) != set(tasks):
        raise ValueError("DB50 case configurations do not match the 50 scorer tasks")
    for task, path in sorted(files.items()):
        if (case := load_case(path)).case_id.upper() != task:
            raise ValueError(f"DB50 case ID mismatch: {task}")
        if (timeout := int(case.scorer.get("timeout_sec", 0))) < (req := MIN_TIMEOUTS.get(task, 180)):
            raise ValueError(f"DB50 {task} scorer.timeout_sec={timeout} < required {req}")
def verify_delta():
    if not ((r := subprocess.run(["delta-cli", "--version"], check=True, capture_output=True, text=True, timeout=30)).stdout.strip() or r.stderr.strip()):
        raise ValueError("delta-cli --version produced no version")
def main():
    (p := argparse.ArgumentParser()).add_argument("--expect-delta-cli", action="store_true")
    if importlib.util.find_spec("discovery_suite") is not None:
        raise RuntimeError("discovery_suite leaked into controller image")
    from rdkit import Chem
    if Chem.MolToSmiles(Chem.MolFromSmiles("CCO")) != "CCO":
        raise RuntimeError("RDKit smoke check failed")
    from ldm_rl.cases.config import load_case
    verify_cases(Path("/opt/ldm-rl/rl/src/ldm_rl/cases/db50"), Path("/opt/ldm-rl/rl/docker/db50/scorer_manifest.json"), load_case)
    p.parse_args().expect_delta_cli and verify_delta()
if __name__ == "__main__":
    main()
