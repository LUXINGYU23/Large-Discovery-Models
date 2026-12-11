#!/usr/bin/env python3
"""Apply the audited task-specific path rewrites to a staged payload."""

import argparse
import json
from pathlib import Path


def prepare(task_dir, config):
    for rule in config["path_rewrites"]:
        path = task_dir / rule["file"]
        content = path.read_text(encoding="utf-8")
        if rule["from"] not in content:
            raise ValueError(f"expected rewrite absent: {path}: {rule['from']}")
        content = content.replace(rule["from"], rule["to"])
        if rule["from"] in content:
            raise ValueError(f"rewrite failed: {path}")
        path.write_text(content, encoding="utf-8")
    for path in task_dir.rglob("*.py"):
        content = path.read_text(encoding="utf-8")
        for forbidden in ("/opt/bench", "/grade", "/opt/models"):
            if forbidden in content:
                raise ValueError(f"unreviewed hard-coded path {forbidden}: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    tasks = json.loads(args.manifest.read_text(encoding="utf-8"))["tasks"]
    for task_dir in sorted(args.root.iterdir()):
        if task_dir.is_dir():
            prepare(task_dir / "bench", tasks[task_dir.name])


if __name__ == "__main__":
    main()
