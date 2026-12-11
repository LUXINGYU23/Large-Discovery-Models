"""Zero-leakage and path-integrity security gates for DB50 public views."""

import json
import re
from pathlib import Path

import yaml

DB50_DIR = Path(__file__).parents[1] / "src/ldm_rl/cases/db50"
REGISTRY_PATH = DB50_DIR / "registry.yaml"

FORBIDDEN_FILENAMES = frozenset({
    "score.py",
    "batch_score.py",
    "verify.py",
    "incumbent.json",
    "benchmark.json",
    "test.sh",
    "oracle_verification.json",
})
FORBIDDEN_DIR_NAMES = frozenset({"_verifier_refs", "verifier_env", "tests"})
SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"\bLTAI[A-Za-z0-9]{8,}"),
    re.compile(r"\bhf_[A-Za-z0-9]{16,}"),
)
PUBLIC_PATH_RE = re.compile(r"/workspace/inputs/public/([A-Za-z0-9_./-]+)")


def _contains_equal(obj, target) -> bool:
    if obj == target:
        return True
    if isinstance(obj, dict):
        return any(_contains_equal(v, target) for v in obj.values())
    if isinstance(obj, list):
        return any(_contains_equal(v, target) for v in obj)
    return False


def test_no_forbidden_verifier_or_incumbent_files_in_db50_public():
    registry = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
    assert len(registry["tasks"]) == 50

    for entry in registry["tasks"]:
        tid = entry["task_id"]
        pub_dir = DB50_DIR / tid / "public"
        assert pub_dir.is_dir(), f"missing public/ directory for {tid}"
        assert (pub_dir / "task.md").is_file(), f"missing public/task.md for {tid}"
        assert (pub_dir / "public_spec.json").is_file(), f"missing public/public_spec.json for {tid}"

        for path in pub_dir.rglob("*"):
            rel_parts = set(path.relative_to(pub_dir).parts)
            assert not (rel_parts & FORBIDDEN_DIR_NAMES), f"forbidden dir in {path}"
            if path.is_file():
                assert path.name not in FORBIDDEN_FILENAMES, f"forbidden file {path}"


def test_no_residual_opt_bench_paths_and_all_rewritten_targets_exist():
    registry = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
    for entry in registry["tasks"]:
        tid = entry["task_id"]
        pub_dir = DB50_DIR / tid / "public"
        for path in sorted(pub_dir.rglob("*")):
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            assert "/opt/bench" not in text, f"residual /opt/bench path in {path}"
            for match in PUBLIC_PATH_RE.finditer(text):
                rel = match.group(1)
                while rel and not (pub_dir / rel).is_file() and rel[-1] in ".,;:!?)":
                    rel = rel[:-1]
                assert rel and (pub_dir / rel).is_file(), (
                    f"dangling /workspace/inputs/public/{match.group(1)} reference in {path}"
                )
            if path.suffix.lower() == ".json":
                def _reject(val):
                    raise ValueError(f"non-finite JSON constant {val}")

                json.loads(text.lstrip("\ufeff"), parse_constant=_reject)


def test_no_secrets_or_tokens_anywhere_in_db50():
    for path in sorted(DB50_DIR.rglob("*")):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for pattern in SECRET_PATTERNS:
            assert not pattern.search(text), f"secret-like token matched {pattern.pattern!r} in {path}"


def test_no_public_json_matches_local_incumbent_reference():
    """If local tmp/db_analysis incumbent references are present, ensure zero public match."""
    repo_outer = Path(__file__).resolve().parents[4]
    analysis_root = repo_outer / "tmp/db_analysis"
    if not analysis_root.is_dir():
        return

    registry = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
    for entry in registry["tasks"]:
        tid = entry["task_id"]
        candidates = (
            analysis_root / "incumbents" / f"{tid}.json",
            analysis_root / "final87_meta" / tid / "tests/_verifier_refs/incumbent.json",
        )
        incumbent_path = next((p for p in candidates if p.is_file()), None)
        if incumbent_path is None:
            continue
        incumbent = json.loads(incumbent_path.read_text(encoding="utf-8-sig"))
        pub_dir = DB50_DIR / tid / "public"
        for json_path in sorted(pub_dir.rglob("*.json")):
            doc = json.loads(json_path.read_text(encoding="utf-8-sig"))
            assert not _contains_equal(doc, incumbent), (
                f"public file {json_path} contains incumbent candidate for {tid}"
            )
