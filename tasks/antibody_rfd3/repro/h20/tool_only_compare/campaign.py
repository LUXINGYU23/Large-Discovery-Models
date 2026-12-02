"""Run real smoke tests and then the matched two-seed experiments on H20."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

from .generators import METHODS
from .run import CONFIG, ROOT, atomic


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "campaign.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another driver is using this experiment directory")
        execute(args, output)


def execute(args, output):
    methods = tuple(dict.fromkeys(args.methods))
    states = {}

    def invoke(method, seed, stage, steps=None):
        path = output / stage / method / f"seed-{seed}"
        path.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-m", __package__ + ".run", method,
                   "--seed", str(seed), "--stage", stage, "--root", str(args.root.resolve()),
                   "--config", str(args.config.resolve()), "--gpu", str(args.gpu), "--output", str(path)]
        if steps is not None:
            command.extend(("--stop-after-batch", str(steps)))
        key = f"{stage}/{method}/seed-{seed}" + ("/pilot" if steps is not None else "")
        states[key] = {"status": "running", "path": str(path)}
        atomic(output / "campaign.json", states)
        with (path / "driver.log").open("a") as stream:
            stream.write(f"\n[{datetime.now(timezone.utc).isoformat()}] {key}\n")
            stream.flush()
            code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT).returncode
        states[key].update(status="succeeded" if code == 0 else "failed", exit_code=code)
        atomic(output / "campaign.json", states)
        print(f"{key} exit={code}", flush=True)
        return code == 0

    gated = [method for method in methods if invoke(method, 42, "smoke")]
    # The 64-score pilot is formal Seed 42's first batch. Resume it after the gate.
    pilots = {method: invoke(method, 42, "formal", steps=1) for method in gated}
    for method in gated:
        if pilots[method]:
            invoke(method, 42, "formal")
        invoke(method, 43, "formal")


if __name__ == "__main__":
    main()
