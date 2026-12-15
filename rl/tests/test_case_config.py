from pathlib import Path

import pytest
import yaml

from ldm_rl.cases.config import load_case


def write_case(path: Path, *, pool_size: int = 16) -> None:
    path.write_text(
        yaml.safe_dump(
            {
                "case_id": "fixture",
                "version": "1",
                "metric": "objective",
                "direction": "maximize",
                "candidate": {"format": "json", "suffixes": [".json"], "max_bytes": 100, "submit_max": 4},
                "images": {"scorer": "scorer", "task_image": "task", "agent": "agent"},
                "scorer": {"argv": ["score"], "timeout_sec": 300},
                "bo": {
                    "encoder": {"name": "ScienceEncoder", "version": "v1"},
                    "gp": {"kernel": "rbf", "lengthscale": "sqrt_d", "feature_scale_floor": 0.2, "min_fit": 2},
                    "selector": {"name": "ucb_topk", "beta": 1.0, "pool_size": pool_size, "k": 2, "seed": 0},
                },
                "reward": {"utility": "improvement_over_incumbent"},
                "public": {
                    "instruction": "public/task.md",
                    "files": [],
                    "metric_keys": ["objective"],
                    "failure_reasons": ["invalid_candidate", "scorer_failed", "timeout"],
                },
                "campaign": {"rounds": 20, "leaves": 4},
            }
        ),
        encoding="utf-8",
    )


def test_load_case_checks_both_pool_limits(tmp_path):
    path = tmp_path / "case.yaml"
    write_case(path)
    case = load_case(path)
    assert case.root == tmp_path.resolve()
    assert case.version == "1"
    with pytest.raises(ValueError, match="at least 20"):
        load_case(path, m=5)
    write_case(path, pool_size=15)
    with pytest.raises(ValueError, match="at least 16"):
        load_case(path, m=1)


def test_legacy_db50_and_db87_case_paths_map_to_db36():
    from ldm_rl.cases.config import CASES_DIR, resolve_case_config_path

    expected = CASES_DIR / "db36" / "D305" / "case.yaml"
    for legacy in ("db50", "db87"):
        assert resolve_case_config_path(CASES_DIR / legacy / "D305" / "case.yaml") == expected
        assert resolve_case_config_path(CASES_DIR / legacy / "d305" / "case.yaml") == expected
        case = load_case(CASES_DIR / legacy / "D305" / "case.yaml")
        assert case.case_id == "d305" and case.root == expected.parent.resolve()
