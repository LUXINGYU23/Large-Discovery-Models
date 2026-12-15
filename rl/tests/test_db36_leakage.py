"""Zero-leakage and path-integrity security gates for DB36 public views."""

import json
import math
import os
import re
from pathlib import Path

import pytest
import yaml

DB36_DIR = Path(__file__).parents[1] / "src/ldm_rl/cases/db36"
REGISTRY_PATH = DB36_DIR / "registry.yaml"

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

ANCHOR_KEY_RE = re.compile(
    r"(incumbent|published_sota|frontier_target|published_frontier|target_frontier|"
    r"published_best_score|proven_convex_lower_bound|frozen_record|"
    r"best_known|oracle_|log_residual_scaling|normalization)",
    re.IGNORECASE,
)
NUMERIC_NORM_RE = re.compile(r"normalized\s+(?:progress|score|reward)\s+is\s*\([^)\n]+\)\s*/\s*\d", re.IGNORECASE)
FORBIDDEN_MD_PHRASES = (
    "incumbent",
    "frozen record",
    "frozen_record",
    "reward = 1",
    "reward=(",
    "frontier target",
    "published human frontier",
    "published best",
    "proven convex",
    "human_reference_cost",
    "12671.278",
    "12671.280",
    "~7580",
    "~3740",
    "29,824,049",
    "29824049",
    "153123",
)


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
    for env_key in ("LDMRL_HF_DB36_CACHE", "LDMRL_HF_DB87_CACHE"):
        env_cache = os.environ.get(env_key)
        if env_cache and Path(env_cache).is_dir():
            hf_cache = Path(env_cache)
            break
    for parent in Path(__file__).resolve().parents[:6]:
        if hf_cache is None and (parent / "tmp/hf_db50_cache").is_dir():
            hf_cache = parent / "tmp/hf_db50_cache"
        if analysis_root is None and (parent / "tmp/db_analysis").is_dir():
            analysis_root = parent / "tmp/db_analysis"
    if hf_cache is None:
        shared = Path("/Aidata/shared/xingyulu/ldm-rl/cache/hf_db36_e1f0b5a2")
        if (shared / "final_human/tasks").is_dir():
            hf_cache = shared
    return hf_cache, analysis_root


def _check_incumbents_against_public(
    db87_dir: Path,
    tasks: list[dict],
    *,
    hf_cache: Path | None,
    analysis_root: Path | None,
) -> int:
    checked = 0
    for entry in tasks:
        tid = entry["task_id"]
        candidates = []
        if hf_cache is not None:
            candidates.append(hf_cache / "final_human/tasks" / tid / "tests/_verifier_refs/incumbent.json")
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
        pub_dir = db87_dir / tid / "public"
        for json_path in sorted(pub_dir.rglob("*.json")):
            doc = json.loads(json_path.read_text(encoding="utf-8-sig"))
            assert not _contains_equal(doc, incumbent), (
                f"public file {json_path} contains incumbent candidate for {tid}"
            )
    return checked


def _load_incumbent_anchors(task_ids: list[str]) -> dict[str, float | None]:
    """Load Oracle incumbent objective scalars from db87 manifest, local cache, or db50 manifest."""
    anchors: dict[str, float | None] = {}
    rl_root = Path(__file__).parents[1]

    for manifest_rel in ("docker/db36/scorer_manifest.json",):
        manifest_path = rl_root / manifest_rel
        if manifest_path.is_file():
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            for tid, cfg in (data.get("tasks") or {}).items():
                val = (cfg.get("oracle_anchors") or {}).get("incumbent_objective")
                if tid not in anchors and isinstance(val, (int, float)) and not isinstance(val, bool):
                    anchors[tid] = float(val)

    hf_cache, _ = _find_local_ref_roots()
    if hf_cache is not None:
        ov_path = hf_cache / "final_human/oracle_verification.json"
        ov_results = json.loads(ov_path.read_text(encoding="utf-8"))["results"] if ov_path.is_file() else {}
        for tid in task_ids:
            if tid in anchors:
                continue
            tdir = hf_cache / "final_human/tasks" / tid
            if not tdir.is_dir():
                continue
            found = None
            for rel in (
                "tests/verifier_env/payload/benchmark.json",
                "tests/_verifier_refs/benchmark.json",
                "tests/verifier_env/payload/records.json",
            ):
                p = tdir / rel
                if not p.is_file():
                    continue
                doc = json.loads(p.read_text(encoding="utf-8-sig"))
                for key in ("incumbent_score", "incumbent_objective", "incumbent_minutes", "incumbent_obj", "reference"):
                    val = doc.get(key)
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        found = float(val)
                        break
                if found is not None:
                    break
            if found is None and tid == "D043" and tid in ov_results:
                bpath = tdir / "tests/verifier_env/payload/baseline.json"
                if bpath.is_file():
                    ref = float(json.loads(bpath.read_text(encoding="utf-8-sig"))["reflectance"])
                    found = ref * (1.0 - float(ov_results[tid]["oracle_reward"]))
            elif found is None and tid == "D294" and tid in ov_results:
                bpath = tdir / "tests/verifier_env/payload/benchmark.json"
                if bpath.is_file():
                    ref = float(json.loads(bpath.read_text(encoding="utf-8-sig"))["reference"])
                    found = ref * (1.0 - float(ov_results[tid]["oracle_reward"]))
            elif found is None and tid == "D561":
                found = 3740.0
            if found is not None:
                anchors[tid] = found
    return anchors


def _inc_tokens(val: float | None) -> list[str]:
    if val is None or val == 0:
        return []
    tokens = set()
    raw = str(val)
    if len(raw.lstrip("-")) >= 4:
        tokens.add(raw)
    fmts = (
        (f"{val:.8f}", f"{val:.6f}", f"{val:.4f}", f"{val:.3f}")
        if abs(val) < 0.05
        else (f"{val:.6f}", f"{val:.4f}", f"{val:.3f}")
    )
    for fmt in fmts:
        trimmed = fmt.rstrip("0").rstrip(".")
        if len(trimmed.lstrip("-")) >= 4 and abs(val) >= 0.001:
            tokens.add(trimmed)
        if len(fmt.lstrip("-")) >= 5 and "." in fmt:
            tokens.add(fmt)
    return sorted(tokens, key=len, reverse=True)


def _scan_public_dir_for_anchors(tid: str, pub_dir: Path, inc_val: float | None) -> list[str]:
    """Return any detected Oracle incumbent/frontier anchor leaks in public JSON or task.md."""
    residuals: list[str] = []
    tokens = _inc_tokens(inc_val)
    check_numeric = inc_val is not None and abs(inc_val) >= 1e-3 and inc_val not in (0, 1, 2, -1)

    for json_path in sorted(pub_dir.rglob("*.json")):
        obj = json.loads(json_path.read_text(encoding="utf-8-sig"))

        def _walk(node, path=""):
            if isinstance(node, dict):
                for key, value in node.items():
                    if ANCHOR_KEY_RE.search(str(key)):
                        residuals.append(f"{tid}/{json_path.name}:{path}.{key}")
                    else:
                        _walk(value, f"{path}.{key}")
            elif isinstance(node, list):
                for item in node:
                    _walk(item, path)
            elif isinstance(node, (int, float)) and not isinstance(node, bool):
                if check_numeric and math.isclose(float(node), float(inc_val), rel_tol=1e-4, abs_tol=1e-4):
                    residuals.append(f"{tid}/{json_path.name}:{path} numeric leaf {node} matches incumbent {inc_val}")
            elif isinstance(node, str):
                if any(re.search(r"(?<![0-9.])" + re.escape(tok) + r"(?![1-9])", node) for tok in tokens):
                    residuals.append(f"{tid}/{json_path.name}:{path} string value leaked anchor")
                low = node.lower()
                if any(w in low for w in ("incumbent", "reward=", "reward =", "human_reference_cost", "~7580", "~3740")):
                    residuals.append(f"{tid}/{json_path.name}:{path} wording leaked anchor")

        _walk(obj)

    md_text = (pub_dir / "task.md").read_text(encoding="utf-8")
    for lineno, line in enumerate(md_text.splitlines(), 1):
        low = line.lower()
        if (
            any(w in low for w in FORBIDDEN_MD_PHRASES)
            or NUMERIC_NORM_RE.search(line)
            or any(re.search(r"(?<![0-9.])" + re.escape(tok) + r"(?![1-9])", line) for tok in tokens)
        ):
            residuals.append(f"{tid}/task.md:{lineno}: {line[:80]}")
    return residuals


def test_no_forbidden_verifier_or_incumbent_files_in_db36_public():
    registry = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
    assert len(registry["tasks"]) == 36

    for entry in registry["tasks"]:
        tid = entry["task_id"]
        pub_dir = DB36_DIR / tid / "public"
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
        pub_dir = DB36_DIR / tid / "public"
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


def test_no_secrets_or_tokens_anywhere_in_db36():
    for path in sorted(DB36_DIR.rglob("*")):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for pattern in SECRET_PATTERNS:
            assert not pattern.search(text), f"secret-like token matched {pattern.pattern!r} in {path}"


def test_no_public_json_matches_local_incumbent_reference():
    """Compare all 36 public views against local HF cache incumbents when present."""
    hf_cache, analysis_root = _find_local_ref_roots()
    if hf_cache is None and analysis_root is None:
        return
    registry = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
    checked = _check_incumbents_against_public(
        DB36_DIR, registry["tasks"], hf_cache=hf_cache, analysis_root=analysis_root
    )
    if hf_cache is not None and (hf_cache / "final_human/tasks/D910").is_dir():
        assert checked == 36, f"expected 36/36 incumbents checked under {hf_cache}, got {checked}"


def test_incumbent_checker_catches_leak_in_hf_cache_layout(tmp_path):
    """Verify the HF cache incumbent gate catches an injected leak and passes when clean."""
    db36 = tmp_path / "db36"
    pub = db36 / "D305/public"
    pub.mkdir(parents=True)
    cache = tmp_path / "hf_db36_cache"
    inc_dir = cache / "final_human/tasks/D305/tests/_verifier_refs"
    inc_dir.mkdir(parents=True)
    incumbent = {"x": [1.0, 2.0, 3.0]}
    (inc_dir / "incumbent.json").write_text(json.dumps(incumbent), encoding="utf-8")

    (pub / "public_spec.json").write_text(json.dumps({"baseline_candidate": {"x": [9.0, 9.0, 9.0]}}), encoding="utf-8")
    assert _check_incumbents_against_public(db36, [{"task_id": "D305"}], hf_cache=cache, analysis_root=None) == 1

    (pub / "public_spec.json").write_text(json.dumps({"leaked": incumbent}), encoding="utf-8")
    with pytest.raises(AssertionError, match="contains incumbent candidate"):
        _check_incumbents_against_public(db36, [{"task_id": "D305"}], hf_cache=cache, analysis_root=None)


def test_no_oracle_incumbent_anchors_in_public_specs_or_instructions():
    """Public specs and task.md must not disclose Oracle incumbent target scores or normalization anchors."""
    registry = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
    task_ids = [row["task_id"] for row in registry["tasks"]]
    anchors = _load_incumbent_anchors(task_ids)

    rl_root = Path(__file__).parents[1]
    hf_cache, _ = _find_local_ref_roots()
    if (rl_root / "docker/db36/scorer_manifest.json").is_file() or (
        hf_cache is not None and (hf_cache / "final_human/tasks/D910").is_dir()
    ):
        assert len(anchors) == 36, f"expected 36/36 incumbent anchors loaded, got {len(anchors)}"

    residuals: list[str] = []
    for tid in task_ids:
        pub = DB36_DIR / tid / "public"
        residuals.extend(_scan_public_dir_for_anchors(tid, pub, anchors.get(tid)))
    assert not residuals, "Oracle incumbent anchor leaked into public view:\n" + "\n".join(residuals)


def test_anchor_scanner_catches_numeric_json_and_text_leaks(tmp_path):
    """Verify the anchor scanner rejects numeric JSON leaves, anchor keys, and text leaks."""
    pub = tmp_path / "D860/public"
    pub.mkdir(parents=True)
    (pub / "task.md").write_text("# Clean task\n", encoding="utf-8")

    # Clean case passes.
    (pub / "public_spec.json").write_text(json.dumps({"baseline_score": 14628.134}), encoding="utf-8")
    assert _scan_public_dir_for_anchors("D860", pub, 12671.28) == []

    # Numeric JSON leaf leak under an innocuous key name is caught.
    (pub / "public_spec.json").write_text(json.dumps({"other_value": 12671.28}), encoding="utf-8")
    hits = _scan_public_dir_for_anchors("D860", pub, 12671.28)
    assert any("numeric leaf" in h for h in hits)

    # Disallowed anchor key name is caught.
    (pub / "public_spec.json").write_text(json.dumps({"published_best_score_H": 99.0}), encoding="utf-8")
    hits = _scan_public_dir_for_anchors("D860", pub, 12671.28)
    assert any("published_best_score_H" in h for h in hits)

    # Disallowed markdown wording / value is caught.
    (pub / "public_spec.json").write_text(json.dumps({"baseline_score": 14628.134}), encoding="utf-8")
    (pub / "task.md").write_text("Published best H: 12671.280 (published 12671.278)\n", encoding="utf-8")
    hits = _scan_public_dir_for_anchors("D860", pub, 12671.28)
    assert hits



def test_no_champion_threshold_or_legacy_batch_schema_in_public_views():
    """Verify D684 champion threshold and D526/D903/D910/D934 batch protocols are cleanly removed."""
    d684_md = (DB36_DIR / "D684/public/task.md").read_text(encoding="utf-8")
    assert "0.85" not in d684_md and "leaderboard champion" not in d684_md.lower()

    d526_md = (DB36_DIR / "D526/public/task.md").read_text(encoding="utf-8")
    assert "commit all eight designs" not in d526_md.lower()
    assert "two-round protocol" not in d526_md.lower()

    d903_spec = json.loads((DB36_DIR / "D903/public/public_spec.json").read_text(encoding="utf-8"))
    assert "round" not in (d903_spec.get("schema") or {})

    d910_spec = json.loads((DB36_DIR / "D910/public/public_spec.json").read_text(encoding="utf-8"))
    assert "candidates" not in (d910_spec.get("schema") or {})
    assert "candidate" in (d910_spec.get("schema") or {})

    d934_spec = json.loads((DB36_DIR / "D934/public/public_spec.json").read_text(encoding="utf-8"))
    assert "batch_size" not in d934_spec and "rounds" not in d934_spec
    assert "candidates" not in (d934_spec.get("schema") or {})

    # No task public_spec.json or task.md may carry stale 2-round / 8-batch budgets.
    for task_dir in sorted(DB36_DIR.iterdir()):
        if not task_dir.is_dir():
            continue
        spec_path = task_dir / "public/public_spec.json"
        if spec_path.is_file():
            spec = json.loads(spec_path.read_text(encoding="utf-8-sig"))
            if isinstance(spec, dict) and isinstance(spec.get("budget"), dict):
                assert not ({"rounds", "batch"} & set(spec["budget"])), f"stale budget in {spec_path}"
        md_path = task_dir / "public/task.md"
        if md_path.is_file():
            md_text = md_path.read_text(encoding="utf-8")
            assert '"rounds": 2' not in md_text and "20 rounds of eight" not in md_text.lower(), (
                f"stale budget in {md_path}"
            )
