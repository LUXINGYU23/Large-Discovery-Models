"""Concurrent independent episode sampling with one infrastructure retry."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

from .run_episode import run_episode
from .spec import EpisodeRecord, episode_dir


def run_group(specs, case, profile, data_root, *, max_parallel):
    def guarded(spec):
        try:
            return run_episode(spec, case, profile, data_root)
        except Exception as exc:  # noqa: BLE001 -- isolate every trial failure
            folder = episode_dir(data_root, spec)
            folder.mkdir(parents=True, exist_ok=True)
            interrupted = sorted(path.name for path in folder.parent.glob(folder.name + ".interrupted-*")
                                 if path.is_dir())
            record = EpisodeRecord(str(folder.relative_to(Path(data_root))), "infra_failure", "env_error",
                                   None, [], folder / "calls.jsonl", {}, {"error": str(exc)},
                                   interrupted=interrupted)
            if not (folder / "spec.json").exists():
                (folder / "spec.json").write_text(json.dumps(asdict(spec)) + "\n")
            data = asdict(record)
            data["calls"] = str(record.calls)
            (folder / "record.json").write_text(json.dumps(data) + "\n")
            return record

    def sample(spec):
        record = guarded(spec)
        if record.status == "infra_failure" and record.failure not in ("prompt_too_long", "unknown"):
            record = guarded(replace(spec, attempt=spec.attempt + 1))
        return record

    with ThreadPoolExecutor(max_workers=max_parallel) as pool:
        return list(pool.map(sample, specs))
