"""Opt-in comparison against the configured local scoring image."""

import os
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.config import load_case
from ldm_rl.cases.scorer import LocalDockerScorer, SandboxScorerRunner
from ldm_rl.sandbox.docker import DockerSandbox


def scorer_containers():
    result = subprocess.run(["docker", "ps", "--format", "{{.Names}}"],
                            capture_output=True, text=True, check=True)
    return {name for name in result.stdout.splitlines() if name.startswith(("ldm-case-", "ldmsb-"))}


@pytest.mark.skipif(os.environ.get("C5_REAL_SCORER") != "1", reason="requires the configured scoring image")
def test_d085_real_scorers_match():
    before = scorer_containers()
    case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
    valid = {"model_weights": [1, 1, 1], "model_share": 1.0, "memory": 1,
             "penetration": 1, "surface_share": 0, "mix": 1, "wind_power": 1,
             "strat": 1, "mix_depth": 1, "weather": 0}
    invalid = {**valid, "model_share": -1}
    runners = [LocalDockerScorer(), SandboxScorerRunner(DockerSandbox(),
               {"cpu": 4, "memory": "8Gi"}, "docker", {})]
    pairs = []
    for candidate, timeout in [(valid, 300), (invalid, 300), (valid, 0.001)]:
        configured = replace(case, scorer={**case.scorer, "timeout_sec": timeout})
        results = [CaseAdapter(configured, runner).evaluate(candidate) for runner in runners]
        pair = [result[0] for result in results]
        print("comparison", pair, "errors", [result[1].get("error") for result in results], flush=True)
        assert pair[0] == pair[1]
        pairs.append(pair[0])
    assert pairs[0]["status"] == "succeeded"
    assert pairs[1]["status"] in ("invalid", "failed")
    assert pairs[2]["reason"] == "timeout"
    assert not scorer_containers() - before
