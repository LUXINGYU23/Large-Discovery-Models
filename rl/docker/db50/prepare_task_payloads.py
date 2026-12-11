#!/usr/bin/env python3
"""Apply the audited task-specific path rewrites to a staged payload."""
import argparse
import json
from pathlib import Path


def prepare(task_dir, config):
    for rule in config["path_rewrites"]:
        path = task_dir / rule["file"]
        if rule["from"] not in (txt := path.read_text(encoding="utf-8")) or rule["from"] in (txt := txt.replace(rule["from"], rule["to"])):
            raise ValueError(f"rewrite failed: {path}: {rule['from']}")
        path.write_text(txt, encoding="utf-8")
    for path in task_dir.rglob("*.py"):
        if bad := next((f for f in ("/opt/bench", "/grade", "/opt/models") if f in path.read_text(encoding="utf-8")), None):
            raise ValueError(f"unreviewed hard-coded path {bad}: {path}")
def main():
    p = argparse.ArgumentParser()
    for fl in ("--manifest", "--root"):
        p.add_argument(fl, type=Path, required=True)
    args = p.parse_args()
    tasks = json.loads(args.manifest.read_text(encoding="utf-8"))["tasks"]
    for d in sorted(d for d in args.root.iterdir() if d.is_dir()):
        prepare(d / "bench", tasks[d.name])
if __name__ == "__main__":
    main()
