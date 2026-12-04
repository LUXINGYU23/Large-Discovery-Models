"""Concurrent independent episode sampling with one infrastructure retry."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from .run_episode import run_episode


def run_group(specs, case, profile, data_root, *, max_parallel):
    def sample(spec):
        record = run_episode(spec, case, profile, data_root)
        if record.status == "infra_failure" and record.failure not in ("prompt_too_long", "unknown"):
            record = run_episode(replace(spec, attempt=spec.attempt + 1), case, profile, data_root)
        return record

    with ThreadPoolExecutor(max_workers=max_parallel) as pool:
        return list(pool.map(sample, specs))
