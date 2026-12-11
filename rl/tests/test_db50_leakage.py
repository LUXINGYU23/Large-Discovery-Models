"""Zero-leakage and path-integrity security gates for DB50 public views."""

import json
import os
import re
from pathlib import Path

import pytest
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
WORKSPACE_PATH_RE = re.compile(r"/workspace/([A-Za-z0-9_./-]+)")
WORKSPACE_ALLOWED_PREFIXES = ("inputs/", "candidate.json", "candidates")


def _contains_equal(obj, target) -> bool:
    if obj == target:
        return True
    if isinstance(obj, dict):
        return any(_contains_equal(v, target) for v in obj.values())
    if isinstance(obj, list):
        return any(_contains_equal(v, target) for v in obj)
    return False


def _find_local_ref_roots() -> tuple[Path | None, Path | None]:
    hf_cache: Path | None = None
    analysis_root: Path | None = None
    env_cache = os.environ.get("LDMRL_HF_DB50_CACHE")
    if env_cache and Path(env_cache).is_dir():
        hf_cache = Path(env_cache)
    for parent in Path(__file__).resolve().parents[:6]:
        if hf_cache is None and (parent / "tmp/hf_db50_cache").is_dir():
            hf_cache = parent / "tmp/hf_db50_cache"
        if analysis_root is None and (parent / "tmp/db_analysis").is_dir():
            analysis_root = parent / "tmp/db_analysis"
    return hf_cache, analysis_root


def _check_incumbents_against_public(db50_dir: Path, tasks: list[dict], *, hf_cache: Path | None,
                                     analysis_root: Path | None) -> int:
    checked = 0
    for entry in tasks:
        tid = entry["task_id"]
        candidates = []
        if hf_cache is not None:
            candidates.append(hf_cache / "final/tasks" / tid / "tests/_verifier_refs/incumbent.json")
        if analysis_root is not None:
            candidates.extend((
                analysis_root / "incumbents" / f"{tid}.json",
                analysis_root / "final87_meta" / tid / "tests/_verifier_refs/incumbent.json",
            ))
        incumbent_path = next((p for p in candidates if p.is_file()), None)
        if incumbent_path is None:
            continue
        incumbent = json.loads(incumbent_path.read_text(encoding="utf-8-sig"))
        checked += 1
        pub_dir = db50_dir / tid / "public"
        for json_path in sorted(pub_dir.rglob("*.json")):
            doc = json.loads(json_path.read_text(encoding="utf-8-sig"))
            assert not _contains_equal(doc, incumbent), (
                f"public file {json_path} contains incumbent candidate for {tid}"
            )
    return checked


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


def test_no_residual_opt_bench_or_workspace_public_paths_and_all_targets_exist():
    registry = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
    for entry in registry["tasks"]:
        tid = entry["task_id"]
        pub_dir = DB50_DIR / tid / "public"
        for path in sorted(pub_dir.rglob("*")):
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            assert "/opt/bench" not in text, f"residual /opt/bench path in {path}"
            assert "/workspace/public_spec.json" not in text, f"residual /workspace/public_spec.json in {path}"
            for match in WORKSPACE_PATH_RE.finditer(text):
                raw_rel = match.group(1)
                if raw_rel.startswith(WORKSPACE_ALLOWED_PREFIXES):
                    continue
                rel = raw_rel.rstrip(".,;:!?)")
                assert not (rel and (pub_dir / rel).is_file()), (
                    f"unrewritten /workspace/{raw_rel} reference to public file in {path}"
                )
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
    """Compare all 50 public views against local hf_db50_cache / db_analysis incumbents when present."""
    hf_cache, analysis_root = _find_local_ref_roots()
    if hf_cache is None and analysis_root is None:
        return
    registry = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
    checked = _check_incumbents_against_public(
        DB50_DIR, registry["tasks"], hf_cache=hf_cache, analysis_root=analysis_root
    )
    if hf_cache is not None:
        assert checked == 50, f"expected 50/50 incumbents checked under {hf_cache}, got {checked}"


def test_incumbent_checker_catches_leak_in_hf_cache_layout(tmp_path):
    """Verify the hf_db50_cache incumbent gate catches an injected leak and passes when clean."""
    db50 = tmp_path / "db50"
    pub = db50 / "D304/public"
    pub.mkdir(parents=True)
    cache = tmp_path / "hf_db50_cache"
    inc_dir = cache / "final/tasks/D304/tests/_verifier_refs"
    inc_dir.mkdir(parents=True)
    incumbent = {"x": [1.0, 2.0, 3.0]}
    (inc_dir / "incumbent.json").write_text(json.dumps(incumbent), encoding="utf-8")

    (pub / "public_spec.json").write_text(json.dumps({"baseline_candidate": {"x": [9.0, 9.0, 9.0]}}), encoding="utf-8")
    assert _check_incumbents_against_public(db50, [{"task_id": "D304"}], hf_cache=cache, analysis_root=None) == 1

    (pub / "public_spec.json").write_text(json.dumps({"leaked": incumbent}), encoding="utf-8")
    with pytest.raises(AssertionError, match="contains incumbent candidate"):
        _check_incumbents_against_public(db50, [{"task_id": "D304"}], hf_cache=cache, analysis_root=None)


def test_no_oracle_incumbent_anchors_in_public_specs_or_instructions():
    """Public specs and task.md must not disclose Oracle incumbent target scores or normalization anchors."""
    manifest_path = Path(__file__).parents[1] / "docker/db50/scorer_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["tasks"]
    anchor_key_re = re.compile(
        r"(incumbent|published_sota|frontier_target|published_frontier|frozen_record|"
        r"best_known|oracle_|log_residual_scaling|normalization)",
        re.IGNORECASE,
    )

    def _inc_tokens(val):
        if val is None or val == 0:
            return []
        tokens = set()
        raw = str(val)
        if len(raw.lstrip("-")) >= 4:
            tokens.add(raw)
        for fmt in (f"{val:.6f}", f"{val:.4f}", f"{val:.3f}"):
            trimmed = fmt.rstrip("0").rstrip(".")
            if len(trimmed.lstrip("-")) >= 4 and abs(val) >= 0.01:
                tokens.add(trimmed)
            if len(fmt.lstrip("-")) >= 5 and "." in fmt:
                tokens.add(fmt)
        return sorted(tokens, key=len, reverse=True)

    residuals = []
    for tid, cfg in sorted(manifest.items()):
        pub = DB50_DIR / tid / "public"
        tokens = _inc_tokens(cfg["oracle_anchors"]["incumbent_objective"])
        for json_path in sorted(pub.rglob("*.json")):
            obj = json.loads(json_path.read_text(encoding="utf-8-sig"))

            def _walk(node, path=""):
                if isinstance(node, dict):
                    for key, value in node.items():
                        if anchor_key_re.search(str(key)):
                            residuals.append(f"{tid}/{json_path.name}:{path}.{key}")
                        else:
                            _walk(value, f"{path}.{key}")
                elif isinstance(node, list):
                    for item in node:
                        _walk(item, path)
                elif isinstance(node, str):
                    if any(re.search(r"(?<![0-9.])" + re.escape(tok) + r"(?![0-9])", node) for tok in tokens):
                        residuals.append(f"{tid}/{json_path.name}:{path} value leaked anchor")
                    if "incumbent" in node.lower() or "reward=" in node.lower():
                        residuals.append(f"{tid}/{json_path.name}:{path} wording leaked anchor")

            _walk(obj)
        md_text = (pub / "task.md").read_text(encoding="utf-8")
        numeric_norm_re = re.compile(r"normalized\s+(?:progress|score|reward)\s+is\s*\([^)\n]+\)\s*/\s*\d", re.IGNORECASE)
        for lineno, line in enumerate(md_text.splitlines(), 1):
            low = line.lower()
            if (
                any(
                    w in low
                    for w in (
                        "incumbent",
                        "frozen record",
                        "frozen_record",
                        "reward = 1",
                        "reward=(",
                        "frontier target",
                        "published human frontier",
                    )
                )
                or numeric_norm_re.search(line)
                or any(re.search(r"(?<![0-9.])" + re.escape(tok) + r"(?![0-9])", line) for tok in tokens)
            ):
                residuals.append(f"{tid}/task.md:{lineno}: {line[:80]}")
    assert not residuals, "Oracle incumbent anchor leaked into public view:\n" + "\n".join(residuals)
