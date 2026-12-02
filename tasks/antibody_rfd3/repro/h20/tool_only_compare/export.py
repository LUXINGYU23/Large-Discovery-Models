"""Emit an audited snapshot of the completed formal scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .run import bootstrap, compatible, load_json, receipt_scores, round_input, sha256


def collect(root, stage="formal"):
    reports = []
    for path in sorted((root / stage).glob("*/seed-*/summary.json")):
        report = load_json(path)
        protocol = report["protocol"]
        bank = Path(protocol["workspace"]) / protocol["config"]["seed_bank"]
        if sha256(bank) != protocol["bank_sha256"]:
            raise ValueError(f"Initialization bank changed for {path}")
        history = bootstrap(bank)
        seen = {r["sequence"] for r in history}
        receipts = {}
        for batch in report["batches"]:
            index = batch["batch"]
            rule = round_input(history, index)
            if load_json(path.parent / f"batch-{index:02}" / "input.json") != rule:
                raise ValueError(f"Incorrect feedback history in {path}, batch {index}")
            evaluations = [row for row in report["evaluations"] if row["batch"] == index]
            if len(evaluations) != batch["evaluated"]:
                raise ValueError(f"Incorrect evaluation count in {path}, batch {index}")
            for row in evaluations:
                source = row["oracle_receipt"]
                sequence = row["sequence"]
                if sequence in seen or not compatible(sequence, rule["parent"], rule["anchors"]):
                    raise ValueError(f"Duplicate or anchor mismatch in {path}")
                seen.add(sequence)
                if source not in receipts:
                    receipts[source] = receipt_scores(load_json(source), protocol["binary_sha256"])
                if receipts[source][sequence] != row["energy"]:
                    raise ValueError(f"Stored energy disagrees with {source}")
            history.extend(evaluations)
        if len(history) != 16 + len(report["evaluations"]):
            raise ValueError(f"One or more observations lack a reported batch in {path}")
        reports.append(report)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--stage", choices=("formal", "smoke", "pilot"), default="formal")
    args = parser.parse_args()
    print(json.dumps(collect(args.experiment, args.stage), ensure_ascii=True, allow_nan=False))


if __name__ == "__main__":
    main()
