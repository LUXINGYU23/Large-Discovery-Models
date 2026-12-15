#!/usr/bin/env python3
"""Check optional DB36 case configurations and an embedded Delta CLI."""

import argparse
import importlib.util
import json
import subprocess
from pathlib import Path

import yaml

MIN_TIMEOUTS = {
    "D669": 900, "D684": 300, "D689": 300, "D713": 300, "D766": 300,
    "D767": 300, "D789": 300, "D790": 600, "D791": 600, "D792": 600,
    "D794": 420, "D797": 300, "D802": 420, "D812": 300, "D814": 600,
    "D815": 900, "D819": 600, "D860": 300, "D861": 300,
}


def _load_task_ids(manifest_path):
    raw = manifest_path.read_text(encoding="utf-8")
    doc = json.loads(raw) if manifest_path.suffix == ".json" else yaml.safe_load(raw)
    tasks = doc["tasks"]
    if isinstance(tasks, dict):
        return set(tasks)
    return {row["task_id"] for row in tasks}


def verify_cases(case_root, manifest_path, load_case):
    tasks = _load_task_ids(manifest_path)
    files = {path.parent.name: path for path in case_root.glob("D[0-9][0-9][0-9]/case.yaml")}
    if len(tasks) != 36 or set(files) != set(tasks):
        raise ValueError("DB36 case configurations do not match the 36 scorer tasks")
    for task, path in sorted(files.items()):
        case = load_case(path)
        if case.case_id.upper() != task:
            raise ValueError(f"DB36 case ID mismatch: {task}")
        timeout = int(case.scorer.get("timeout_sec", 0))
        min_timeout = MIN_TIMEOUTS.get(task, 180)
        if timeout < min_timeout:
            raise ValueError(f"DB36 {task} scorer.timeout_sec={timeout} < required {min_timeout}")


def verify_delta():
    result = subprocess.run(["delta-cli", "--version"], check=True, capture_output=True,
                            text=True, timeout=30)
    if not (result.stdout.strip() or result.stderr.strip()):
        raise ValueError("delta-cli --version produced no version")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expect-delta-cli", action="store_true")
    args = parser.parse_args()
    if importlib.util.find_spec("discovery_suite") is not None:
        raise RuntimeError("discovery_suite leaked into controller image")
    from rdkit import Chem

    if Chem.MolToSmiles(Chem.MolFromSmiles("CCO")) != "CCO":
        raise RuntimeError("RDKit smoke check failed")
    from ldm_rl.cases.config import load_case

    image_root = Path("/opt/ldm-rl/rl")
    verify_cases(image_root / "src/ldm_rl/cases/db36",
                 image_root / "src/ldm_rl/cases/db36/registry.yaml", load_case)
    if args.expect_delta_cli:
        verify_delta()


if __name__ == "__main__":
    main()
