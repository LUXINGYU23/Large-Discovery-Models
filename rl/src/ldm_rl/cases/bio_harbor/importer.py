"""Generic Harbor suite importer materializing LDM-RL discovery_bench cases."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import os
import re
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any

import yaml

from ldm_rl.cases.config import CaseConfig

_UNSET = object()
_SAFE_TASK_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_MANIFEST_FILENAMES = (
    "all_cases.txt",
    "train_cases.txt",
    "eval_cases.txt",
    "train_base_cases.txt",
    "eval_base_cases.txt",
    "train_design_cases.txt",
    "eval_design_cases.txt",
    "family_a_cases.txt",
    "family_m_cases.txt",
    "family_v_cases.txt",
    "manifest.json",
)
_RESERVED_TASK_IDS = frozenset(name.lower() for name in _MANIFEST_FILENAMES)
_OUT_DIR_LOCKS_GUARD = threading.Lock()
_OUT_DIR_LOCKS: dict[Path, threading.Lock] = {}

FORBIDDEN_PUBLIC_NAMES = frozenset({
    ".verifier_token",
    "task_spec.json",
    "baseline.json",
    "smoke_valid.json",
    "ldm_grade.py",
    "grade_struct.py",
    "grade_dock.py",
    "harbor_test.sh",
    "assets.json",
    "target.a3m",
    "antigen_def.txt",
    "verification_report.json",
    "report.json",
    "reward.json",
    "reward.txt",
})

VALID_SCIENTIFIC_STATUSES = frozenset({
    "engineering",
    "calibration_pending",
    "reviewed",
    "quarantined",
})

_DEFAULT_FAMILY_SUBDIRS = ("absolut", "minibinder", "vhh", "A", "M", "V")
_FAMILY_NAME_MAP = {
    "absolut": "A",
    "minibinder": "M",
    "vhh": "V",
    "dock": "S",
    "a": "A",
    "m": "M",
    "v": "V",
    "s": "S",
}
_DEFAULT_ALLOWED_FAMILIES = frozenset({"A", "M", "V"})

_DEFAULT_FAILURE_REASONS_A = ("invalid_candidate", "scorer_failed", "timeout")
_DEFAULT_FAILURE_REASONS_STRUCT = ("invalid_candidate", "invalid_vhh", "scorer_failed", "timeout")

_NEUTRAL_METADATA_KEYS = (
    "target_group_id",
    "split",
    "task_digest",
    "candidate_format",
    "verifier_entrypoint",
    "asset_relpath",
    "model_revision",
    "failure_reasons",
    "scientific_status",
    "homology_cluster_id",
    "public_policy_version",
    "verifier_image_id",
    "antigen_def_sha256",
    "tool_profile",
    "public_structure_mode",
)


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MMCIF_AA3 = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
})
_MMCIF_ALLOWED_CATS = frozenset({"_entry", "_cell", "_symmetry", "_atom_site"})

# Exact audited v6 CLI addendum permitted once in tools-design-v1 M/V instruction.md.
TOOLS_DESIGN_V1_CLI_SECTION = (
    "## Available CLI Tools\n"
    "\n"
    "Optional command-line design helpers are available via `bio-tool`:\n"
    "\n"
    "- Check service readiness:\n"
    "  ```bash\n"
    "  bio-tool health\n"
    "  ```\n"
    "- Run a design helper (`rfd3`, `proteinmpnn`, or `solublempnn`) with a JSON object request:\n"
    "  ```bash\n"
    "  bio-tool call rfd3 --input <request.json> --output <response.json>\n"
    "  bio-tool call proteinmpnn --input <request.json> --output <response.json>\n"
    "  bio-tool call solublempnn --input <request.json> --output <response.json>\n"
    "  ```\n"
    "  Pass `--input -` to read JSON from stdin and omit `--output` to print JSON to stdout.\n"
    "\n"
    "### JSON Envelope\n"
    "\n"
    "Each `bio-tool call` sends one UTF-8 JSON object and returns one UTF-8 JSON object:\n"
    "\n"
    '- Success (HTTP 200): `{"req_id": "...", "tool": "<name>", "status": "ok", "timing_sec": 0.0, "result": {...}}`\n'
    '- Error (non-2xx): `{"req_id": "...", "tool": "<name>", "error": "..."}`\n'
)

# Mirrors upstream bio_bench/verify_suite.py PARTIAL_BLACKBOX_FORBIDDEN_PHRASES.
PARTIAL_BLACKBOX_FORBIDDEN_PHRASES: tuple[str, ...] = (
    # Scorer / model / metric / config leaks
    "absolut!",
    "lattice binding energy",
    "binding energy",
    "ipsae",
    "esmfold2",
    "biohub/esmfold2",
    "1 seed",
    "1 sample",
    "no templates",
    "target-only msa",
    "folded without msa",
    "folding template",
    "sequence folding",
    "vhh_check",
    "novelty.enabled",
    "/opt/bench/",
    "/opt/absolut",
    "ldm_grade.py",
    "grade_struct.py",
    "stateless verifier",
    "verifier-side",
    "anarci",
    "hmmer",
    # Scoring-source / evaluation-source leaks
    "computational evaluat",
    "offline evaluation",
    "offline scoring",
    "simulated scoring",
    "blind evaluation",
    "wet-lab",
    "wet lab",
    "experimental assay",
    "real experiment",
    "in silico",
    "evaluation_notice",
    "verifier oracle",
    "private target msa",
    "model weights",
    # Network / dynamic-tool / external-budget leaks
    "no-network",
    "offline sandbox",
    "sandbox network policy",
    "allowlist",
    "no internet",
    "tools.md",
    "bio-tool",
    "bio-agent:v",
    "tools-a-v1",
    "tools-base-v2",
    "tools-design-v1",
    "timeout_sec",
    "memory_mb",
    "storage_mb",
    "execution_budget",
)


def _sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_suite_sha256sums(sub_root: Path, *, required: bool = False) -> bool:
    """Verify complete, unique 1:1 SHA256SUMS coverage inside a distributed suite root."""
    sums_path = sub_root / "SHA256SUMS"
    if not sums_path.exists() and not sums_path.is_symlink():
        if required:
            raise FileNotFoundError(f"missing required suite SHA256SUMS: {sums_path}")
        return False
    _assert_no_symlink_chain(sums_path, sub_root, label="suite SHA256SUMS")
    root_resolved = sub_root.resolve()
    seen_paths: set[str] = set()
    for lineno, raw in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        m = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        if not m:
            raise ValueError(f"{sums_path}:{lineno}: malformed SHA256SUMS line")
        expected_sha, rel_str = m.group(1), m.group(2)
        target = _resolve_contained_relpath(sub_root, rel_str, label=f"SHA256SUMS entry {rel_str!r}")
        rel_norm = target.relative_to(root_resolved).as_posix()
        if rel_norm == "SHA256SUMS":
            raise ValueError(f"{sums_path}:{lineno}: SHA256SUMS must not list itself")
        if rel_norm in seen_paths:
            raise ValueError(f"{sums_path}:{lineno}: duplicate SHA256SUMS entry for {rel_norm!r}")
        seen_paths.add(rel_norm)
        if not target.is_file():
            raise FileNotFoundError(f"{sums_path}:{lineno}: missing file {rel_str!r}")
        actual_sha = _sha256_file(target)
        if actual_sha != expected_sha:
            raise ValueError(
                f"{sums_path}:{lineno}: SHA256 mismatch for {rel_str!r}: "
                f"expected {expected_sha}, got {actual_sha}"
            )
    if not seen_paths:
        raise ValueError(f"{sums_path}: empty SHA256SUMS")

    disk_files: set[str] = set()
    for item in root_resolved.rglob("*"):
        if item.is_symlink():
            raise ValueError(f"symlink forbidden inside checksummed suite root: {item}")
        if item.is_file():
            rel = item.relative_to(root_resolved).as_posix()
            if rel != "SHA256SUMS":
                disk_files.add(rel)
    if seen_paths != disk_files:
        missing_from_sums = sorted(disk_files - seen_paths)
        extra_in_sums = sorted(seen_paths - disk_files)
        raise ValueError(
            f"{sums_path}: incomplete SHA256SUMS coverage: "
            f"missing={missing_from_sums[:10]} (total {len(missing_from_sums)}), "
            f"extra={extra_in_sums[:10]} (total {len(extra_in_sums)})"
        )
    return True


def _validate_scorer_specs_manifest(
    specs_root: Path,
    *,
    suite_manifest: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Require and validate scorer_specs/MANIFEST.json (full 1:1 coverage, SHA256, release binding)."""
    manifest_path = specs_root / "MANIFEST.json"
    _assert_no_symlink_chain(manifest_path, specs_root, label="scorer_specs MANIFEST.json")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing required scorer_specs MANIFEST.json: {manifest_path}")
    doc = _load_json(manifest_path)
    if not isinstance(doc, dict):
        raise ValueError(f"{manifest_path}: MANIFEST.json must be a JSON object")

    raw_files = doc.get("entries") if "entries" in doc else doc.get("files")
    if isinstance(raw_files, dict):
        entries = [{"path": k, **(v if isinstance(v, dict) else {"sha256": v})} for k, v in raw_files.items()]
    elif isinstance(raw_files, list):
        entries = raw_files
    else:
        raise ValueError(f"{manifest_path}: 'entries'/'files' must be a list or object")
    if not entries:
        raise ValueError(f"{manifest_path}: 'entries'/'files' must not be empty")

    # Release and policy binding against suite MANIFEST.json when both declare them.
    if isinstance(suite_manifest, dict) and suite_manifest:
        spec_rel = doc.get("release")
        suite_rel = _first_non_empty(
            suite_manifest.get("release"),
            suite_manifest.get("suite_release"),
            suite_manifest.get("dataset_release"),
        )
        if spec_rel is not None and suite_rel is not None and str(spec_rel).strip() != str(suite_rel).strip():
            raise ValueError(
                f"scorer_specs release mismatch: scorer_specs MANIFEST.json declares {spec_rel!r} "
                f"but suite MANIFEST.json declares {suite_rel!r}"
            )
        spec_pol = _normalize_optional_int(doc.get("public_policy_version"), field="scorer_specs.public_policy_version")
        suite_pol = _normalize_optional_int(suite_manifest.get("public_policy_version"), field="suite.public_policy_version")
        if spec_pol is not None and suite_pol is not None and spec_pol != suite_pol:
            raise ValueError(
                f"scorer_specs public_policy_version mismatch: scorer_specs={spec_pol} vs suite={suite_pol}"
            )

    root_resolved = specs_root.resolve()
    by_rel: dict[str, dict[str, Any]] = {}
    for idx, rec in enumerate(entries):
        if not isinstance(rec, dict):
            raise ValueError(f"{manifest_path}: invalid entry at index {idx}")
        raw_rel = rec.get("path")
        if not isinstance(raw_rel, str) or not raw_rel.strip():
            raise ValueError(f"{manifest_path}: missing path at index {idx}")
        fpath = _resolve_contained_relpath(root_resolved, raw_rel, label=f"scorer_specs entry {raw_rel!r}")
        rel_norm = fpath.relative_to(root_resolved).as_posix()
        if rel_norm == "MANIFEST.json":
            raise ValueError(f"{manifest_path}: MANIFEST.json must not list itself")
        if rel_norm in by_rel:
            raise ValueError(f"{manifest_path}: duplicate entry path {rel_norm!r}")
        exp_sha = rec.get("sha256")
        if not isinstance(exp_sha, str) or not _SHA256_RE.fullmatch(exp_sha.lower()):
            raise ValueError(f"{manifest_path}: invalid sha256 for {rel_norm!r}")
        if not fpath.is_file():
            raise FileNotFoundError(f"{manifest_path}: missing file {rel_norm!r}")
        raw_size = rec.get("bytes") if rec.get("bytes") is not None else rec.get("size")
        if raw_size is not None:
            exp_size = _normalize_optional_int(raw_size, field=f"scorer_specs[{rel_norm}].size")
            if exp_size is None or exp_size < 0 or fpath.stat().st_size != exp_size:
                raise ValueError(
                    f"{manifest_path}: size mismatch for {rel_norm!r}: "
                    f"expected {raw_size!r}, got {fpath.stat().st_size}"
                )
        actual_sha = _sha256_file(fpath)
        if actual_sha != exp_sha.lower():
            raise ValueError(
                f"{manifest_path}: SHA256 mismatch for {rel_norm!r}: "
                f"expected {exp_sha}, got {actual_sha}"
            )
        by_rel[rel_norm] = rec

    disk_files: set[str] = set()
    for item in root_resolved.rglob("*"):
        if item.is_symlink():
            raise ValueError(f"symlink forbidden inside scorer_specs directory: {item}")
        if item.is_file():
            rel = item.relative_to(root_resolved).as_posix()
            if rel != "MANIFEST.json":
                disk_files.add(rel)
    if set(by_rel.keys()) != disk_files:
        extra = sorted(disk_files - set(by_rel.keys()))
        missing = sorted(set(by_rel.keys()) - disk_files)
        raise ValueError(
            f"{manifest_path}: scorer_specs file coverage mismatch: "
            f"extra={extra[:10]} (total {len(extra)}), missing={missing[:10]} (total {len(missing)})"
        )
    return by_rel


def _resolve_scorer_spec_path(
    task_dir: Path,
    suite_root: Path,
    task_id: str,
    scorer_specs_dir: str | Path | None,
    *,
    suite_manifest: dict[str, Any] | None = None,
    verified_manifest_entries: dict[str, dict[str, Any]] | None = None,
    expected_task_digest: str | None = None,
) -> Path:
    """Resolve task_spec.json from trusted-operator --scorer-specs-dir or legacy local Harbor tree."""
    if scorer_specs_dir is None:
        p = task_dir / "tests" / "verifier_env" / "task_spec.json"
        _assert_no_symlink_chain(p, suite_root, label="Harbor task_spec.json")
        if not p.is_file():
            raise FileNotFoundError(f"missing Harbor task_spec.json: {p}")
        return p
    specs_root = Path(scorer_specs_dir).expanduser().resolve()
    manifest_entries = (
        verified_manifest_entries
        if verified_manifest_entries is not None
        else _validate_scorer_specs_manifest(specs_root, suite_manifest=suite_manifest)
    )
    fam_code = task_id[:1].upper()
    fam_subdir = {"A": "absolut", "M": "minibinder", "V": "vhh"}.get(fam_code, fam_code.lower())
    candidates = [
        specs_root / fam_subdir / task_id / "scorer_spec.json",
        specs_root / fam_code / task_id / "scorer_spec.json",
        specs_root / task_id / "scorer_spec.json",
        specs_root / fam_subdir / task_id / "task_spec.json",
    ]
    for cand in candidates:
        if cand.exists() or cand.is_symlink():
            _assert_no_symlink_chain(cand, specs_root, label="operator scorer_spec.json")
            if cand.is_file():
                rel_norm = cand.resolve().relative_to(specs_root).as_posix()
                entry = manifest_entries.get(rel_norm)
                if entry is None:
                    raise ValueError(
                        f"unmanifested operator scorer_spec.json for {task_id!r}: {rel_norm!r}"
                    )
                exp_sha = str(entry["sha256"]).lower()
                actual_sha = _sha256_file(cand)
                if actual_sha != exp_sha:
                    raise ValueError(
                        f"operator scorer_spec.json SHA256 mismatch for {task_id!r}: "
                        f"expected {exp_sha}, got {actual_sha}"
                    )
                entry_tid = entry.get("task_id")
                if entry_tid is not None and str(entry_tid) != task_id:
                    raise ValueError(
                        f"scorer_specs MANIFEST.json task_id mismatch for {rel_norm!r}: "
                        f"expected {task_id!r}, got {entry_tid!r}"
                    )
                entry_digest = entry.get("task_digest")
                if entry_digest is not None and not isinstance(entry_digest, str):
                    raise ValueError(
                        f"scorer_specs MANIFEST.json invalid task_digest for {task_id!r}: {entry_digest!r}"
                    )
                norm_expected = str(expected_task_digest).strip().lower() if isinstance(expected_task_digest, str) else ""
                norm_entry = entry_digest.strip().lower() if isinstance(entry_digest, str) else ""
                pol_raw = suite_manifest.get("public_policy_version") if isinstance(suite_manifest, dict) else None
                pol_ver = _normalize_optional_int(pol_raw, field="suite.public_policy_version")
                if pol_ver is None:
                    cand_doc = _load_json(cand)
                    if isinstance(cand_doc, dict):
                        pol_ver = _normalize_optional_int(
                            cand_doc.get("public_policy_version"),
                            field="task_spec.public_policy_version",
                        )
                if pol_ver is not None and pol_ver >= 6:
                    if not norm_expected:
                        raise ValueError(
                            f"catalog.jsonl missing required task_digest for {task_id!r} "
                            f"(public_policy_version={pol_ver})"
                        )
                    if not norm_entry:
                        raise ValueError(
                            f"scorer_specs MANIFEST.json missing required task_digest for {task_id!r} "
                            f"(public_policy_version={pol_ver})"
                        )
                if norm_expected and norm_entry and norm_entry != norm_expected:
                    raise ValueError(
                        f"scorer_specs MANIFEST.json task_digest mismatch for {task_id!r}: "
                        f"catalog={expected_task_digest!r}, scorer_specs={entry_digest!r}"
                    )
                return cand
    raise FileNotFoundError(
        f"missing operator scorer_spec.json for {task_id!r} under {specs_root}"
    )


def _tokenize_mmcif(text: str) -> list[tuple[str, str]]:
    """Tokenize an mmCIF string into ``(kind, value)`` pairs (``word``, ``quoted``, ``semi``)."""
    tokens: list[tuple[str, str]] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch == "#":
            nl = text.find("\n", i)
            i = n if nl == -1 else nl + 1
            continue
        if ch == ";" and (i == 0 or text[i - 1] == "\n"):
            pos = i + 1
            end = -1
            while pos < n:
                nl = text.find("\n", pos)
                if nl == -1:
                    break
                if nl + 1 < n and text[nl + 1] == ";":
                    end = nl + 1
                    break
                pos = nl + 1
            if end == -1:
                raise ValueError("Unterminated multiline semicolon text block in mmCIF")
            tokens.append(("semi", text[i + 1:end]))
            i = end + 1
            continue
        if ch in ("'", '"'):
            quote = ch
            j = i + 1
            while j < n:
                if text[j] == quote and (j + 1 == n or text[j + 1] in " \t\r\n"):
                    break
                j += 1
            if j >= n:
                raise ValueError(f"Unterminated {quote}-quoted string in mmCIF")
            tokens.append(("quoted", text[i + 1:j]))
            i = j + 1
            continue
        j = i
        while j < n and text[j] not in " \t\r\n":
            j += 1
        tokens.append(("word", text[i:j]))
        i = j
    return tokens


def _validate_target_only_cif(
    cif_path: Path,
    public_spec: dict[str, Any],
    *,
    task_id: str,
    policy_version: int | None = None,
) -> None:
    """Validate target.cif digest and producer-equivalent mmCIF sanitization purity (H03/H8a)."""
    raw = cif_path.read_bytes()
    actual_sha = _sha256_file(cif_path)
    require_v6 = policy_version is not None and policy_version >= 6

    expected_sha = public_spec.get("target_only_cif_sha256")
    if require_v6:
        if not isinstance(expected_sha, str) or not _SHA256_RE.fullmatch(expected_sha.strip().lower()):
            raise ValueError(
                f"task {task_id!r}: public_structure_mode='target_only_cif' under public_policy_version={policy_version} "
                "requires valid 64-hex public_spec.target_only_cif_sha256"
            )
    if expected_sha is not None and str(expected_sha).strip().lower() != actual_sha:
        raise ValueError(
            f"task {task_id!r}: target.cif SHA256 mismatch against target_only_cif_sha256: "
            f"expected {expected_sha}, got {actual_sha}"
        )

    ref_struct = public_spec.get("reference_structure")
    raw_chains = ref_struct.get("chains") if isinstance(ref_struct, dict) else None
    exp_chains = (
        [str(c).strip() for c in raw_chains if str(c).strip()]
        if isinstance(raw_chains, list)
        else []
    )
    if require_v6 and not exp_chains:
        raise ValueError(
            f"task {task_id!r}: public_structure_mode='target_only_cif' under public_policy_version={policy_version} "
            "requires non-empty public_spec.reference_structure.chains"
        )

    text = raw.decode("utf-8", errors="strict")
    if "HETATM" in text:
        raise ValueError(f"task {task_id!r}: target.cif contains forbidden HETATM records")

    lower_text = text.lower()
    for forbidden_tag in ("_entity_poly.pdbx_seq_one_letter_code_can", "_struct_ref_seq.", "pdbx_binder", "baseline_sequence"):
        if forbidden_tag in lower_text:
            raise ValueError(f"task {task_id!r}: target.cif contains prohibited metadata tag {forbidden_tag!r}")

    tokens = _tokenize_mmcif(text)
    if not tokens:
        raise ValueError(f"task {task_id!r}: target.cif is empty")

    data_blocks = 0
    categories: set[str] = set()
    atom_loop_cols: list[str] | None = None
    atom_loop_rows: list[list[str]] = []

    idx = 0
    n_tok = len(tokens)
    while idx < n_tok:
        kind, val = tokens[idx]
        if kind == "word" and val.lower().startswith("data_"):
            data_blocks += 1
            idx += 1
            continue
        if kind == "word" and val.lower().startswith(("save_", "stop_", "global_")):
            raise ValueError(f"task {task_id!r}: disallowed mmCIF control token {val!r} in target.cif")
        if kind == "word" and val.lower() == "loop_":
            idx += 1
            headers: list[str] = []
            while idx < n_tok and tokens[idx][0] == "word" and tokens[idx][1].startswith("_"):
                tag = tokens[idx][1]
                if "." not in tag:
                    raise ValueError(f"task {task_id!r}: malformed mmCIF loop tag {tag!r} in target.cif")
                categories.add(tag.split(".", 1)[0])
                headers.append(tag)
                idx += 1
            if not headers:
                raise ValueError(f"task {task_id!r}: empty mmCIF loop_ header in target.cif")
            ncols = len(headers)
            values: list[str] = []
            while idx < n_tok:
                tk, tv = tokens[idx]
                if tk == "word" and (
                    tv.startswith("_")
                    or tv.lower() == "loop_"
                    or tv.lower().startswith(("data_", "save_", "stop_", "global_"))
                ):
                    break
                values.append(tv)
                idx += 1
            if len(values) % ncols != 0:
                raise ValueError(
                    f"task {task_id!r}: malformed mmCIF loop row count in target.cif: "
                    f"{len(values)} values not divisible by {ncols} columns"
                )
            if any(h.split(".", 1)[0] == "_atom_site" for h in headers):
                if atom_loop_cols is not None:
                    raise ValueError(f"task {task_id!r}: multiple _atom_site loops forbidden in target.cif")
                atom_loop_cols = headers
                for start in range(0, len(values), ncols):
                    atom_loop_rows.append(values[start:start + ncols])
            continue
        if kind == "word" and val.startswith("_"):
            if "." not in val:
                raise ValueError(f"task {task_id!r}: malformed mmCIF tag {val!r} in target.cif")
            categories.add(val.split(".", 1)[0])
            if idx + 1 >= n_tok:
                raise ValueError(f"task {task_id!r}: missing value for mmCIF tag {val!r} in target.cif")
            idx += 2
            continue
        raise ValueError(f"task {task_id!r}: unexpected mmCIF token {val!r} in target.cif")

    if data_blocks != 1:
        raise ValueError(f"task {task_id!r}: target.cif must contain exactly 1 data_ block, got {data_blocks}")

    disallowed_cats = sorted(categories - _MMCIF_ALLOWED_CATS)
    if disallowed_cats:
        raise ValueError(
            f"task {task_id!r}: target.cif contains disallowed metadata categories: {disallowed_cats}"
        )

    if atom_loop_cols is None or "_atom_site.group_PDB" not in atom_loop_cols:
        raise ValueError(f"task {task_id!r}: target.cif missing _atom_site.group_PDB")
    if not atom_loop_rows:
        raise ValueError(f"task {task_id!r}: target.cif has zero _atom_site rows")

    col_idx = {name: pos for pos, name in enumerate(atom_loop_cols)}
    grp_i = col_idx["_atom_site.group_PDB"]
    chain_i = col_idx.get("_atom_site.auth_asym_id")
    if chain_i is None:
        chain_i = col_idx.get("_atom_site.label_asym_id")
    comp_i = col_idx.get("_atom_site.auth_comp_id")
    if comp_i is None:
        comp_i = col_idx.get("_atom_site.label_comp_id")
    seq_i = col_idx.get("_atom_site.auth_seq_id")
    if seq_i is None:
        seq_i = col_idx.get("_atom_site.label_seq_id")
    ins_i = col_idx.get("_atom_site.pdbx_PDB_ins_code")
    model_i = col_idx.get("_atom_site.pdbx_PDB_model_num")
    if chain_i is None or comp_i is None or seq_i is None:
        raise ValueError(
            f"task {task_id!r}: target.cif missing required _atom_site columns (asym_id/comp_id/seq_id)"
        )

    models: set[str] = set()
    ordered_chains: list[str] = []
    seen_chains: set[str] = set()
    non_aa: set[str] = set()
    residues: set[tuple[str, str, str]] = set()
    prev_chain: str | None = None

    for row in atom_loop_rows:
        grp = row[grp_i].upper()
        if grp != "ATOM":
            raise ValueError(
                f"task {task_id!r}: target.cif _atom_site.group_PDB={grp!r} != 'ATOM'"
            )
        if model_i is not None:
            models.add(row[model_i])
        cname = row[chain_i]
        if cname != prev_chain:
            if cname in seen_chains:
                raise ValueError(
                    f"task {task_id!r}: interleaved duplicate chain segment {cname!r} in target.cif"
                )
            seen_chains.add(cname)
            ordered_chains.append(cname)
            prev_chain = cname
        rname = row[comp_i].upper()
        if rname not in _MMCIF_AA3:
            non_aa.add(rname)
        seq_raw = row[seq_i]
        ins_raw = row[ins_i] if ins_i is not None else ""
        if ins_raw in ("?", "."):
            ins_raw = ""
        try:
            int(seq_raw)
        except ValueError as exc:
            raise ValueError(
                f"task {task_id!r}: non-integer residue seqid {seq_raw!r} on chain {cname!r} in target.cif"
            ) from exc
        residues.add((cname, seq_raw, ins_raw))

    if len(models) > 1:
        raise ValueError(f"task {task_id!r}: target.cif contains multiple models: {sorted(models)}")
    if non_aa:
        raise ValueError(f"task {task_id!r}: target.cif contains non-canonical amino acids: {sorted(non_aa)}")
    if not residues:
        raise ValueError(f"task {task_id!r}: target.cif contains zero residues")
    if exp_chains and ordered_chains != exp_chains:
        raise ValueError(
            f"task {task_id!r}: target.cif chain mismatch: "
            f"expected {exp_chains}, got {ordered_chains}"
        )


_FORWARDED_CONSTRAINT_KEYS = (
    "max_cysteine",
    "max_aromatic",
    "max_hydrophobic_run",
    "net_charge_range",
    "forbid_regex",
    "hydrophobic_residues",
    "aromatic_residues",
)


def _validate_task_id(raw_id: Any, *, label: str = "task_id") -> str:
    if not isinstance(raw_id, str) or not raw_id:
        raise ValueError(f"invalid {label}: {raw_id!r}")
    if raw_id != raw_id.strip():
        raise ValueError(f"{label} must not contain leading or trailing whitespace: {raw_id!r}")
    if "\x00" in raw_id or "/" in raw_id or "\\" in raw_id or raw_id in (".", ".."):
        raise ValueError(f"{label} must be a single path component: {raw_id!r}")
    if Path(raw_id).name != raw_id:
        raise ValueError(f"{label} must be a single path component: {raw_id!r}")
    if _SAFE_TASK_ID_RE.fullmatch(raw_id) is None:
        raise ValueError(
            f"{label} must start with an ASCII alphanumeric character and contain only "
            f"[A-Za-z0-9._-]: {raw_id!r}"
        )
    if raw_id.lower() in _RESERVED_TASK_IDS:
        raise ValueError(f"{label} collides with reserved manifest filename: {raw_id!r}")
    return raw_id


@contextlib.contextmanager
def _lock_out_dir(out_root: Path):
    """Serialize validation and publication into ``out_root`` across threads and processes."""
    if out_root.is_symlink():
        raise ValueError(f"symlink forbidden for output directory: {out_root}")
    out_root.mkdir(parents=True, exist_ok=True)
    resolved = out_root.resolve()
    with _OUT_DIR_LOCKS_GUARD:
        tlock = _OUT_DIR_LOCKS.setdefault(resolved, threading.Lock())
    with tlock:
        lock_path = resolved / ".import.lock"
        if lock_path.is_symlink():
            raise ValueError(f"symlink forbidden for import lock file: {lock_path}")
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(lock_path, flags, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)


def _assert_replaceable_case_dir(case_dir: Path, resolved_task_id: str) -> None:
    """Refuse to replace non-managed directories or directories holding extra user files."""
    if not case_dir.exists():
        return
    if case_dir.is_symlink() or not case_dir.is_dir():
        raise ValueError(f"refusing to overwrite non-directory or symlink destination: {case_dir}")
    entries = {p.name for p in case_dir.iterdir()}
    unexpected = sorted(entries - {"case.yaml", "public", "verifier"})
    if unexpected:
        raise ValueError(
            f"refusing to overwrite destination {case_dir} containing unrecognized entries: {unexpected}"
        )
    cy = case_dir / "case.yaml"
    if not cy.is_file() or cy.is_symlink():
        raise ValueError(f"refusing to overwrite non-managed directory without case.yaml: {case_dir}")
    try:
        doc = yaml.safe_load(cy.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"refusing to overwrite directory with unreadable case.yaml: {case_dir}") from exc
    meta = doc.get("metadata") if isinstance(doc, dict) else None
    if (
        not isinstance(doc, dict)
        or doc.get("backend") != "discovery_bench"
        or doc.get("case_id") != resolved_task_id.lower()
        or not isinstance(meta, dict)
        or meta.get("task_id") != resolved_task_id
    ):
        raise ValueError(
            f"refusing to overwrite non-managed directory {case_dir} "
            f"(expected discovery_bench case_id={resolved_task_id.lower()!r}, metadata.task_id={resolved_task_id!r})"
        )
    ver_dir = case_dir / "verifier"
    if ver_dir.exists():
        if ver_dir.is_symlink() or not ver_dir.is_dir():
            raise ValueError(f"symlink or non-directory forbidden in destination verifier dir: {ver_dir}")
        ver_entries = {p.name for p in ver_dir.iterdir()}
        extra_ver = sorted(ver_entries - {"task_spec.json"})
        if extra_ver:
            raise ValueError(
                f"refusing to overwrite destination {ver_dir} containing unrecognized entries: {extra_ver}"
            )
        ver_spec = ver_dir / "task_spec.json"
        if not ver_spec.exists() or ver_spec.is_symlink() or not ver_spec.is_file():
            raise ValueError(f"refusing to overwrite destination with missing or non-file verifier spec: {ver_spec}")
    pub_dir = case_dir / "public"
    if pub_dir.exists():
        if pub_dir.is_symlink() or not pub_dir.is_dir():
            raise ValueError(f"refusing to overwrite non-directory destination public entry: {pub_dir}")
        _assert_no_symlink_tree(pub_dir, label="destination public directory")
        pub_doc = doc.get("public")
        declared_files = pub_doc.get("files") if isinstance(pub_doc, dict) else None
        if not isinstance(declared_files, list) or not all(isinstance(f, str) for f in declared_files):
            raise ValueError(
                f"refusing to overwrite destination {case_dir} with invalid public.files metadata"
            )
        normalized_declared: list[str] = []
        for raw_f in declared_files:
            fp = Path(raw_f)
            if not raw_f or fp.is_absolute() or ".." in fp.parts:
                raise ValueError(
                    f"refusing to overwrite destination {case_dir} with unsafe public.files entry: {raw_f!r}"
                )
            normalized_declared.append(fp.as_posix())
        expected_files = {"task.md"} | set(normalized_declared)
        expected_dirs: set[str] = set()
        for rel_str in expected_files:
            parent = Path(rel_str).parent
            while parent != parent.parent and str(parent) not in ("", "."):
                expected_dirs.add(parent.as_posix())
                parent = parent.parent
        for item in pub_dir.rglob("*"):
            rel_posix = item.relative_to(pub_dir).as_posix()
            if item.is_dir():
                if rel_posix not in expected_dirs:
                    raise ValueError(
                        f"refusing to overwrite destination {pub_dir} containing unrecognized directory: {rel_posix!r}"
                    )
            elif rel_posix not in expected_files:
                raise ValueError(
                    f"refusing to overwrite destination {pub_dir} containing unrecognized file: {rel_posix!r}"
                )


def _assert_no_symlink_chain(path: Path, root: Path, *, label: str) -> Path:
    """Verify no component below ``root`` leading to ``path`` is a symlink and check containment."""
    try:
        rel = path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} escapes root {root}: {path}") from exc
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"symlink forbidden for {label}: {cur}")
    root_resolved = root.resolve()
    path_resolved = path.resolve()
    if not path_resolved.is_relative_to(root_resolved):
        raise ValueError(f"{label} escapes root {root_resolved}: {path_resolved}")
    return path_resolved


def _resolve_contained_relpath(root: Path, raw_rel: Any, *, label: str) -> Path:
    """Resolve a relative POSIX path strictly within ``root`` with zero symlinks."""
    if not isinstance(raw_rel, str) or not raw_rel.strip():
        raise ValueError(f"invalid {label}: {raw_rel!r}")
    text = raw_rel.strip()
    if "\x00" in text or "\\" in text or text.startswith("/"):
        raise ValueError(f"{label} must be a safe relative path: {raw_rel!r}")
    rel = Path(text)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts or rel.parts == (".",):
        raise ValueError(f"{label} must be a safe relative path: {raw_rel!r}")
    root_resolved = root.expanduser().resolve()
    return _assert_no_symlink_chain(root_resolved / rel, root_resolved, label=label)


def _assert_no_symlink_tree(root: Path, *, label: str) -> None:
    if root.is_symlink():
        raise ValueError(f"symlink forbidden for {label}: {root}")
    for item in root.rglob("*"):
        if item.is_symlink():
            raise ValueError(f"symlink forbidden for {label}: {item}")


def _validate_declared_task_id(task_spec: dict[str, Any], tid: str) -> None:
    declared_id = task_spec.get("task_id")
    if not isinstance(declared_id, str) or not declared_id:
        raise ValueError(f"missing or invalid task_spec.task_id for task directory {tid!r}")
    if declared_id != tid:
        raise ValueError(f"task_spec.task_id {declared_id!r} does not match task directory {tid!r}")


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object in {path}")
    return data


def _load_catalog(suite_dir: Path) -> dict[str, dict[str, Any]]:
    catalog_path = suite_dir / "catalog.jsonl"
    _assert_no_symlink_chain(catalog_path, suite_dir, label="Harbor catalog.jsonl")
    if not catalog_path.is_file():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    for line in catalog_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if isinstance(row, dict) and row.get("task_id") is not None:
            tid = _validate_task_id(row["task_id"], label="catalog task_id")
            if tid in rows:
                raise ValueError(f"duplicate task_id {tid!r} in {catalog_path}")
            rows[tid] = row
    return rows


def _load_manifest(suite_dir: Path) -> dict[str, Any]:
    manifest_path = suite_dir / "MANIFEST.json"
    _assert_no_symlink_chain(manifest_path, suite_dir, label="Harbor MANIFEST.json")
    if not manifest_path.is_file():
        return {}
    try:
        return _load_json(manifest_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid MANIFEST.json in {suite_dir}: {exc}") from exc


def _first_non_null(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def _first_non_empty(*values: Any) -> Any:
    for value in values:
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return value
    return None


def _normalize_optional_int(value: Any, *, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"invalid boolean value for {field}: {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid integer value for {field}: {value!r}") from exc
    if isinstance(value, float) and float(parsed) != value:
        raise ValueError(f"non-integer float for {field}: {value!r}")
    return parsed


def _normalize_scientific_status(raw: Any, *, task_id: str, source: str) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"invalid scientific_status {raw!r} for task {task_id!r} in {source}")
    norm = raw.strip().lower()
    if norm not in VALID_SCIENTIFIC_STATUSES:
        raise ValueError(
            f"unknown scientific_status {raw!r} for task {task_id!r} in {source} "
            f"(expected one of {sorted(VALID_SCIENTIFIC_STATUSES)})"
        )
    return norm


def _resolve_consistent_field(
    *,
    task_id: str,
    field_name: str,
    values: list[tuple[str, Any]],
    lower: bool = True,
    reject_empty: bool = False,
    case_sensitive: bool = False,
) -> str | None:
    resolved: dict[str, tuple[str, list[str]]] = {}
    empty_sources: list[str] = []
    for source, raw in values:
        if raw is None:
            continue
        text = str(raw).strip()
        if not text:
            empty_sources.append(source)
            continue
        key = text if case_sensitive else text.lower()
        val = key if (lower and not case_sensitive) else text
        if key not in resolved:
            resolved[key] = (val, [source])
        else:
            resolved[key][1].append(source)
    if reject_empty and empty_sources and resolved:
        raise ValueError(
            f"inconsistent {field_name} for task {task_id!r}: empty value in {'/'.join(empty_sources)}"
        )
    if len(resolved) > 1:
        detail = ", ".join(f"{val!r} ({'/'.join(srcs)})" for val, srcs in sorted(resolved.values()))
        raise ValueError(f"inconsistent {field_name} for task {task_id!r}: {detail}")
    if not resolved:
        return None
    return next(iter(resolved.values()))[0]


def _resolve_esmfold_mount(models_root: Path) -> Path:
    resolved = models_root.expanduser().resolve()
    if (resolved / "esmfold2").is_dir():
        return (resolved / "esmfold2").resolve()
    if resolved.name == "esmfold2":
        return resolved
    return (resolved / "esmfold2").resolve()


def _dedupe_str_list(items: list[str] | tuple[str, ...]) -> list[str]:
    out: list[str] = []
    for item in items:
        s = str(item)
        if s and s not in out:
            out.append(s)
    return out


def _detect_public_policy_version(
    manifest: dict[str, Any],
    catalog_row: dict[str, Any],
    task_spec: dict[str, Any],
    public_spec: dict[str, Any],
) -> int | None:
    raw = _first_non_null(
        manifest.get("public_policy_version"),
        catalog_row.get("public_policy_version"),
        task_spec.get("public_policy_version"),
        public_spec.get("public_policy_version"),
    )
    return _normalize_optional_int(raw, field="public_policy_version")


def _parse_reward_contract(scoring_profile: dict[str, Any]) -> tuple[int, float]:
    raw_ver = scoring_profile.get("reward_contract_version")
    ver = 1 if raw_ver is None else _normalize_optional_int(raw_ver, field="reward_contract_version")
    if ver not in (1, 2):
        raise ValueError(f"unsupported reward_contract_version: {raw_ver!r} (expected 1 or 2)")
    if ver == 2:
        raw_inv = scoring_profile.get("invalid_reward", -0.25)
        if isinstance(raw_inv, bool) or not isinstance(raw_inv, (int, float)) or not math.isfinite(float(raw_inv)):
            raise ValueError(f"invalid v2 invalid_reward: {raw_inv!r}")
        return 2, float(raw_inv)
    return 1, 0.0


_STRUCTURE_FILE_SUFFIXES = frozenset({".cif", ".mmcif", ".pdb"})
_COMPRESSED_SUFFIXES = frozenset({".gz", ".bz2", ".xz", ".zst", ".zip", ".tgz", ".tbz2", ".txz", ".tar"})
_DESIGN_PUBLIC_STRUCTURE_MODES = frozenset({"target_only_cif", "target_cif"})


def _is_structure_file(rel: Path) -> bool:
    """Return True for raw or compressed coordinate structure files (e.g. target.cif.gz)."""
    suffixes = [s.lower() for s in rel.suffixes]
    while suffixes and suffixes[-1] in _COMPRESSED_SUFFIXES:
        suffixes.pop()
    return bool(suffixes) and suffixes[-1] in _STRUCTURE_FILE_SUFFIXES


def _rewrite_public_input_paths(text: str, public_files: list[str]) -> str:
    """Rewrite Harbor /workspace/inputs/<file> references to LDM-RL's /workspace/inputs/public/<file>."""
    out = text
    for pub_rel in sorted(public_files, key=len, reverse=True):
        if "\\" in pub_rel:
            raise ValueError(f"backslash forbidden in public file path: {pub_rel!r}")
        guard = "public/public/" if pub_rel.startswith("public/") else "public/"
        pat = re.compile(
            rf"(?<![A-Za-z0-9_./-])/workspace/inputs/(?!{guard}){re.escape(pub_rel)}(?![A-Za-z0-9_/+=-]|\.[A-Za-z0-9])"
        )
        dst = f"/workspace/inputs/public/{pub_rel}"
        out = pat.sub(lambda _m, target=dst: target, out)
    return out


def _copy_public_payload(
    payload_dir: Path,
    public_dir: Path,
    *,
    task_dir: Path,
    policy_version: int | None = None,
    declared_public_files: Any = _UNSET,
    public_structure_mode: str | None = None,
) -> list[str]:
    _assert_no_symlink_chain(payload_dir, task_dir, label="Harbor public payload directory")
    if not payload_dir.is_dir():
        raise FileNotFoundError(f"missing Harbor payload directory: {payload_dir}")
    forbid_tools_md = policy_version is not None and policy_version >= 5
    forbid_structures = str(public_structure_mode or "").strip() == "sequence_only"
    copied: list[str] = []

    if declared_public_files is not _UNSET:
        if not isinstance(declared_public_files, list) or not all(
            isinstance(x, str) and x.strip() for x in declared_public_files
        ):
            raise ValueError(f"invalid public_spec.public_files: {declared_public_files!r}")
        for raw_rel in _dedupe_str_list(declared_public_files):
            if "\\" in raw_rel:
                raise ValueError(f"backslash forbidden in declared public_files: {raw_rel!r}")
            src = _resolve_contained_relpath(payload_dir, raw_rel, label="declared public file")
            rel = src.relative_to(payload_dir.resolve())
            if any(part in FORBIDDEN_PUBLIC_NAMES for part in rel.parts):
                raise ValueError(f"forbidden private file in declared public_files: {raw_rel!r}")
            if forbid_tools_md and rel.name == "TOOLS.md":
                raise ValueError(
                    f"TOOLS.md is forbidden under public_policy_version={policy_version}: {raw_rel!r}"
                )
            if forbid_structures and (_is_structure_file(rel) or rel.suffix.lower() in _COMPRESSED_SUFFIXES):
                raise ValueError(
                    f"structure/archive file forbidden under public_structure_mode='sequence_only': {raw_rel!r}"
                )
            if not src.is_file():
                raise FileNotFoundError(f"declared public file missing from payload: {src}")
            dst = public_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            copied.append(rel.as_posix())
        return sorted(copied)

    for src in sorted(payload_dir.rglob("*")):
        _assert_no_symlink_chain(src, payload_dir, label="Harbor public payload")
        if src.is_dir():
            continue
        rel = src.relative_to(payload_dir)
        rel_posix = rel.as_posix()
        if "\\" in rel_posix or any("\\" in part for part in rel.parts):
            raise ValueError(f"backslash forbidden in Harbor public payload path: {src}")
        if any(part in FORBIDDEN_PUBLIC_NAMES for part in rel.parts):
            raise ValueError(f"forbidden private file in Harbor public payload: {src}")
        if forbid_tools_md and src.name == "TOOLS.md":
            raise ValueError(
                f"TOOLS.md is forbidden under public_policy_version={policy_version}: {src}"
            )
        if forbid_structures and (_is_structure_file(rel) or rel.suffix.lower() in _COMPRESSED_SUFFIXES):
            raise ValueError(
                f"structure/archive file forbidden under public_structure_mode='sequence_only': {rel_posix!r}"
            )
        dst = public_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        copied.append(rel_posix)
    return sorted(copied)


def _default_timeout_sec(
    oracle_engine: str,
    task_spec: dict[str, Any],
    public_spec: dict[str, Any],
) -> int:
    if oracle_engine != "struct":
        return 240
    construct = task_spec.get("construct") or public_spec.get("construct") or {}
    copies = int(construct.get("copies") or 1) if isinstance(construct, dict) else 1
    is_multimer = copies > 1 or bool(task_spec.get("is_multimer"))
    return 300 if is_multimer else 180


def _load_existing_out_splits(
    out_root: Path,
    *,
    exclude_task_ids: set[str],
) -> dict[str, tuple[str, str]]:
    """Read target_group_id -> split from existing imported cases under out_root."""
    seen: dict[str, tuple[str, str]] = {}
    if not out_root.is_dir():
        return seen
    exclude_exact = set(exclude_task_ids)
    for child in sorted(out_root.iterdir()):
        if child.is_symlink() or not child.is_dir() or child.name.startswith("."):
            continue
        if child.name in exclude_exact:
            continue
        yaml_path = child / "case.yaml"
        if yaml_path.is_symlink() or not yaml_path.is_file():
            continue
        try:
            doc = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(doc, dict):
            continue
        meta = doc.get("metadata")
        if not isinstance(meta, dict):
            continue
        tid = str(meta.get("task_id") or yaml_path.parent.name)
        group_id = meta.get("target_group_id")
        split = meta.get("split")
        if group_id is None or split is None:
            continue
        group_norm = str(group_id).strip().lower()
        split_norm = str(split).strip().lower()
        if not group_norm or split_norm not in ("train", "eval"):
            continue
        prev = seen.get(group_norm)
        if prev is not None and prev[0] != split_norm:
            raise ValueError(
                f"existing cross-family train/eval split leakage for target_group_id={group_id!r}: "
                f"{prev[1]} has split={prev[0]!r} while {tid} has split={split_norm!r}"
            )
        seen.setdefault(group_norm, (split_norm, tid))
    return seen


def _validate_entries_split_consistency(
    entries: list[tuple[Path, str, dict[str, Any]]],
    *,
    out_dir: str | Path | None = None,
    scorer_specs_dir: str | Path | None = None,
    suite_manifests: dict[Path, dict[str, Any]] | None = None,
    verified_manifest_entries: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Enforce RFC §2.1: a target_group_id must never appear in both train and eval splits."""
    out_root = Path(out_dir).expanduser().resolve() if out_dir is not None else None
    exclude_ids = {tid for _, tid, _ in entries}
    seen_splits: dict[str, tuple[str, str]] = (
        _load_existing_out_splits(out_root, exclude_task_ids=exclude_ids)
        if out_root is not None
        else {}
    )
    cached_spec_entries = verified_manifest_entries
    for suite_root, raw_tid, cat_row in entries:
        tid = _validate_task_id(raw_tid)
        task_dir = suite_root / "tasks" / tid
        _assert_no_symlink_chain(task_dir, suite_root, label="Harbor task directory")
        s_manifest = (suite_manifests or {}).get(suite_root)
        if scorer_specs_dir is not None and cached_spec_entries is None:
            cached_spec_entries = _validate_scorer_specs_manifest(
                Path(scorer_specs_dir).expanduser().resolve(),
                suite_manifest=s_manifest,
            )
        task_spec_path = _resolve_scorer_spec_path(
            task_dir,
            suite_root,
            tid,
            scorer_specs_dir,
            suite_manifest=s_manifest,
            verified_manifest_entries=cached_spec_entries,
            expected_task_digest=(str(cat_row.get("task_digest") or "").strip() or None)
            if isinstance(cat_row, dict)
            else None,
        )
        task_spec = _load_json(task_spec_path)
        _validate_declared_task_id(task_spec, tid)
        pub_path = task_dir / "environment" / "payload" / "public_spec.json"
        _assert_no_symlink_chain(pub_path, suite_root, label="Harbor public_spec.json")
        public_spec = _load_json(pub_path) if pub_path.is_file() else {}

        group_id = _resolve_consistent_field(
            task_id=tid,
            field_name="target_group_id",
            values=[
                ("task_spec.json", task_spec.get("target_group_id")),
                ("catalog.jsonl", cat_row.get("target_group_id")),
                ("public_spec.json", public_spec.get("target_group_id")),
            ],
            lower=True,
            reject_empty=True,
        )
        split_norm = _resolve_consistent_field(
            task_id=tid,
            field_name="split",
            values=[
                ("task_spec.json", task_spec.get("split")),
                ("catalog.jsonl", cat_row.get("split")),
                ("public_spec.json", public_spec.get("split")),
            ],
            lower=True,
        )
        if group_id is None or split_norm is None:
            continue
        if split_norm not in ("train", "eval"):
            raise ValueError(f"invalid split {split_norm!r} for task {tid!r}")
        prev = seen_splits.get(group_id)
        if prev is not None and prev[0] != split_norm:
            raise ValueError(
                f"cross-family train/eval split leakage for target_group_id={group_id!r}: "
                f"{prev[1]} has split={prev[0]!r} while {tid} has split={split_norm!r}"
            )
        seen_splits.setdefault(group_id, (split_norm, tid))


def _validate_suite_split_consistency(
    suite_root: Path,
    selected: list[str],
    catalog: dict[str, dict[str, Any]],
    *,
    out_dir: str | Path | None = None,
    scorer_specs_dir: str | Path | None = None,
    suite_manifest: dict[str, Any] | None = None,
) -> None:
    entries = [(suite_root, tid, catalog.get(tid) or {}) for tid in selected]
    s_manifests = {suite_root: suite_manifest} if suite_manifest is not None else None
    _validate_entries_split_consistency(
        entries,
        out_dir=out_dir,
        scorer_specs_dir=scorer_specs_dir,
        suite_manifests=s_manifests,
    )


def _extract_task_governance(
    *,
    task_id: str,
    task_spec: dict[str, Any],
    public_spec: dict[str, Any],
    catalog_row: dict[str, Any],
) -> tuple[str | None, str | None, bool]:
    """Return ``(split_norm, scientific_status_norm, production_eligible)`` with fail-closed checks."""
    split_norm = _resolve_consistent_field(
        task_id=task_id,
        field_name="split",
        values=[
            ("task_spec.json", task_spec.get("split")),
            ("catalog.jsonl", catalog_row.get("split")),
            ("public_spec.json", public_spec.get("split")),
        ],
        lower=True,
    )
    if split_norm is not None and split_norm not in ("train", "eval"):
        raise ValueError(f"invalid split {split_norm!r} for task {task_id!r}")

    sci_values: list[tuple[str, Any]] = []
    for source, doc in (
        ("task_spec.json", task_spec),
        ("catalog.jsonl", catalog_row),
        ("public_spec.json", public_spec),
    ):
        if "scientific_status" in doc and doc["scientific_status"] is not None:
            sci_values.append(
                (source, _normalize_scientific_status(doc["scientific_status"], task_id=task_id, source=source))
            )
    scientific_status = _resolve_consistent_field(
        task_id=task_id,
        field_name="scientific_status",
        values=sci_values,
        lower=True,
    )

    prod_sources: dict[bool, list[str]] = {}
    for source, doc in (
        ("task_spec.json", task_spec),
        ("catalog.jsonl", catalog_row),
        ("public_spec.json", public_spec),
    ):
        raw_prod = doc.get("production_eligible")
        if raw_prod is None:
            continue
        if not isinstance(raw_prod, bool):
            raise ValueError(
                f"invalid production_eligible {raw_prod!r} for task {task_id!r} in {source}"
            )
        prod_sources.setdefault(raw_prod, []).append(source)
    if len(prod_sources) > 1:
        detail = ", ".join(f"{val!r} ({'/'.join(srcs)})" for val, srcs in sorted(prod_sources.items()))
        raise ValueError(f"inconsistent production_eligible for task {task_id!r}: {detail}")
    production_eligible = next(iter(prod_sources)) if prod_sources else True
    return split_norm, scientific_status, production_eligible


def _discover_suite_roots(
    suite_root: Path,
    *,
    families: list[str] | tuple[str, ...] | None = None,
) -> list[Path]:
    """Return single-family suite root or discovered multi-family suite subdirectories."""
    top_tasks = suite_root / "tasks"
    if top_tasks.is_symlink():
        raise ValueError(f"symlink forbidden for Harbor tasks directory: {top_tasks}")
    if top_tasks.is_dir():
        return [suite_root]

    allowed_codes: set[str]
    if families is not None:
        allowed_codes = set()
        for f in families:
            code = _FAMILY_NAME_MAP.get(str(f).strip().lower())
            if code is None:
                raise ValueError(f"unknown family filter: {f!r}")
            allowed_codes.add(code)
    else:
        allowed_codes = set(_DEFAULT_ALLOWED_FAMILIES)

    discovered: list[Path] = []
    seen: set[Path] = set()
    candidate_names = list(_DEFAULT_FAMILY_SUBDIRS)
    if families is not None:
        for child in sorted(suite_root.iterdir()):
            if child.is_dir() and child.name not in candidate_names:
                candidate_names.append(child.name)

    for name in candidate_names:
        sub = suite_root / name
        if sub.is_symlink():
            raise ValueError(f"symlink forbidden for Harbor family subdirectory: {sub}")
        if not sub.is_dir():
            continue
        tasks_sub = sub / "tasks"
        if tasks_sub.is_symlink():
            raise ValueError(f"symlink forbidden for Harbor tasks directory: {tasks_sub}")
        if not tasks_sub.is_dir():
            continue
        code = _FAMILY_NAME_MAP.get(name.lower())
        if code is None or code not in allowed_codes:
            continue
        resolved = _assert_no_symlink_chain(sub, suite_root, label="Harbor family subdirectory")
        if resolved not in seen:
            seen.add(resolved)
            discovered.append(sub)

    if not discovered:
        raise FileNotFoundError(
            f"missing Harbor tasks directory under {suite_root} "
            "(expected tasks/ or family subdirectories such as absolut/, minibinder/, vhh/)"
        )
    return discovered


def _load_existing_case_id_owners(out_root: Path) -> dict[str, list[str]]:
    owners: dict[str, list[str]] = {}
    if not out_root.is_dir():
        return owners
    for child in sorted(out_root.iterdir()):
        if child.is_symlink() or not child.is_dir() or child.name.startswith("."):
            continue
        owners.setdefault(child.name.lower(), []).append(child.name)
        cy = child / "case.yaml"
        if cy.is_file() and not cy.is_symlink():
            try:
                doc = yaml.safe_load(cy.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            if isinstance(doc, dict):
                cid = str(doc.get("case_id") or "").lower()
                if cid and child.name not in owners.get(cid, ()):
                    owners.setdefault(cid, []).append(child.name)
    return owners


def _check_case_id_collision(
    out_root: Path,
    resolved_task_id: str,
    *,
    existing_owners: dict[str, list[str]] | None = None,
) -> None:
    owners = _load_existing_case_id_owners(out_root) if existing_owners is None else existing_owners
    norm = resolved_task_id.lower()
    for owner in owners.get(norm, ()):
        if owner != resolved_task_id:
            raise ValueError(
                f"normalized case_id collision {norm!r} between {owner!r} and {resolved_task_id!r}"
            )


def _commit_staged_cases(
    staged_cases: list[tuple[Path, Path]],
    staged_manifests: list[tuple[Path, Path]] = (),
) -> None:
    case_backups: list[tuple[Path, Path]] = []
    case_installed: list[Path] = []
    manifest_backups: list[tuple[Path, Path]] = []
    manifest_installed: list[Path] = []
    remaining_case_stages = [s for s, _ in staged_cases]
    remaining_manifest_stages = [s for s, _ in staged_manifests]
    try:
        for stage_dir, case_dir in staged_cases:
            if case_dir.exists():
                backup_dir = case_dir.parent / f".{case_dir.name}.bak-{uuid.uuid4().hex[:8]}"
                case_dir.rename(backup_dir)
                case_backups.append((case_dir, backup_dir))
            stage_dir.rename(case_dir)
            case_installed.append(case_dir)
            remaining_case_stages.remove(stage_dir)
        for stage_file, target_file in staged_manifests:
            if target_file.is_symlink():
                raise ValueError(f"symlink forbidden for manifest output: {target_file}")
            if target_file.exists() and not target_file.is_file():
                raise ValueError(f"non-file destination forbidden for manifest output: {target_file}")
            if target_file.exists():
                backup_file = target_file.parent / f".{target_file.name}.bak-{uuid.uuid4().hex[:8]}"
                target_file.rename(backup_file)
                manifest_backups.append((target_file, backup_file))
            stage_file.rename(target_file)
            manifest_installed.append(target_file)
            remaining_manifest_stages.remove(stage_file)
    except BaseException:
        for target_file in reversed(manifest_installed):
            with contextlib.suppress(OSError):
                target_file.unlink()
        for target_file, backup_file in reversed(manifest_backups):
            with contextlib.suppress(OSError):
                if backup_file.exists() and not target_file.exists():
                    backup_file.rename(target_file)
        for case_dir in reversed(case_installed):
            shutil.rmtree(case_dir, ignore_errors=True)
        for case_dir, backup_dir in reversed(case_backups):
            with contextlib.suppress(OSError):
                if backup_dir.exists() and not case_dir.exists():
                    backup_dir.rename(case_dir)
        for stage_file in remaining_manifest_stages:
            with contextlib.suppress(OSError):
                stage_file.unlink()
        for stage_dir in remaining_case_stages:
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise
    for _, backup_file in manifest_backups:
        with contextlib.suppress(OSError):
            backup_file.unlink()
    for _, backup_dir in case_backups:
        shutil.rmtree(backup_dir, ignore_errors=True)


def _prepare_and_stage_task(
    suite_dir: str | Path,
    task_id: str,
    out_dir: str | Path,
    *,
    assets_root: str | Path,
    models_root: str | Path | None = None,
    gpu: int | str | None = None,
    rounds: int = 10,
    leaves: int = 4,
    submit_max: int = 32,
    pool_size: int = 128,
    selector_k: int = 32,
    selector_beta: float = 2.0,
    selector_seed: int = 0,
    agent_image: str | None = None,
    catalog_row: dict[str, Any] | None = None,
    manifest: dict[str, Any] | None = None,
    include_non_production: bool = False,
    skip_split_check: bool = False,
    skip_collision_check: bool = False,
    scorer_specs_dir: str | Path | None = None,
    verified_manifest_entries: dict[str, dict[str, Any]] | None = None,
) -> tuple[Path, Path]:
    """Validate everything, stage into a sibling directory, and return ``(stage_dir, case_dir)``."""
    safe_task_id = _validate_task_id(task_id)
    suite_root = Path(suite_dir).expanduser().resolve()
    specs_dir_path = Path(scorer_specs_dir).expanduser().resolve() if scorer_specs_dir is not None else None
    task_dir = suite_root / "tasks" / safe_task_id
    _assert_no_symlink_chain(task_dir, suite_root, label="Harbor task directory")
    instruction_src = task_dir / "instruction.md"
    payload_dir = task_dir / "environment" / "payload"
    if manifest is None:
        manifest = _load_manifest(suite_root)
    if catalog_row is None:
        catalog_row = _load_catalog(suite_root).get(safe_task_id) or {}
    if specs_dir_path is not None and verified_manifest_entries is None:
        verified_manifest_entries = _validate_scorer_specs_manifest(specs_dir_path, suite_manifest=manifest)
    task_spec_src = _resolve_scorer_spec_path(
        task_dir,
        suite_root,
        safe_task_id,
        specs_dir_path,
        suite_manifest=manifest,
        verified_manifest_entries=verified_manifest_entries,
        expected_task_digest=(str(catalog_row.get("task_digest") or "").strip() or None)
        if isinstance(catalog_row, dict)
        else None,
    )

    _assert_no_symlink_chain(instruction_src, suite_root, label="Harbor instruction.md")
    _assert_no_symlink_chain(payload_dir, suite_root, label="Harbor payload directory")
    if not instruction_src.is_file():
        raise FileNotFoundError(f"missing Harbor instruction.md: {instruction_src}")

    task_spec = _load_json(task_spec_src)
    _validate_declared_task_id(task_spec, safe_task_id)
    public_spec_path = payload_dir / "public_spec.json"
    _assert_no_symlink_chain(public_spec_path, suite_root, label="Harbor public_spec.json")
    public_spec = _load_json(public_spec_path) if public_spec_path.is_file() else {}

    resolved_task_id = safe_task_id
    if not skip_split_check:
        _validate_suite_split_consistency(
            suite_root,
            [safe_task_id],
            {safe_task_id: catalog_row},
            out_dir=out_dir,
            scorer_specs_dir=specs_dir_path,
            suite_manifest=manifest,
        )

    split_norm, scientific_status, production_eligible = _extract_task_governance(
        task_id=resolved_task_id,
        task_spec=task_spec,
        public_spec=public_spec,
        catalog_row=catalog_row,
    )
    if not production_eligible and not include_non_production:
        raise ValueError(
            f"task {resolved_task_id!r} has production_eligible=False; "
            "pass include_non_production=True to import"
        )

    policy_version = _detect_public_policy_version(manifest, catalog_row, task_spec, public_spec)

    task_family = str(
        _first_non_empty(
            task_spec.get("task_family"),
            public_spec.get("task_family"),
            catalog_row.get("task_family"),
            resolved_task_id[:1],
        )
    ).upper()
    oracle_engine = str(
        _first_non_null(
            task_spec.get("oracle_engine"),
            public_spec.get("oracle_engine"),
            catalog_row.get("oracle_engine"),
            "struct" if task_family in ("M", "V") else "absolut",
        )
    ).lower()

    scoring_profile = task_spec.get("scoring_profile") or {}
    if not isinstance(scoring_profile, dict):
        raise ValueError(f"invalid scoring_profile for task {resolved_task_id!r}")
    reward_contract_version, invalid_reward = _parse_reward_contract(scoring_profile)

    metric = str(_first_non_null(scoring_profile.get("metric"), public_spec.get("objective"), "objective"))
    default_direction = (
        "maximize"
        if reward_contract_version == 2 or oracle_engine != "absolut"
        else "minimize"
    )
    direction = str(
        _first_non_null(
            scoring_profile.get("direction"),
            public_spec.get("direction"),
            default_direction,
        )
    )
    if direction not in ("minimize", "maximize"):
        raise ValueError(f"invalid objective direction {direction!r} for task {resolved_task_id!r}")
    if reward_contract_version == 2 and direction != "maximize":
        raise ValueError(
            f"reward_contract_version=2 requires direction='maximize', got {direction!r} for {resolved_task_id!r}"
        )

    candidate_format = str(
        _first_non_null(
            task_spec.get("candidate_format"),
            public_spec.get("candidate_format"),
            "json",
        )
    )
    resolved_candidate_key = _resolve_consistent_field(
        task_id=resolved_task_id,
        field_name="candidate_key",
        values=[
            ("task_spec.json", task_spec.get("candidate_key")),
            ("public_spec.json", public_spec.get("candidate_key")),
        ],
        lower=False,
        reject_empty=True,
        case_sensitive=True,
    )
    candidate_key = str(resolved_candidate_key or ("cdrh3" if task_family == "A" else "sequence"))
    max_bytes = int(_first_non_null(task_spec.get("max_bytes"), public_spec.get("max_bytes"), 16384))
    constraints = dict(task_spec.get("constraints") or public_spec.get("constraints") or {})

    raw_failure_reasons = _first_non_null(
        scoring_profile.get("failure_reasons"),
        task_spec.get("failure_reasons"),
        public_spec.get("failure_reasons"),
    )
    if isinstance(raw_failure_reasons, list) and raw_failure_reasons:
        failure_reasons = _dedupe_str_list(raw_failure_reasons)
    elif oracle_engine == "struct" or task_family == "V" or task_spec.get("vhh_check"):
        failure_reasons = list(_DEFAULT_FAILURE_REASONS_STRUCT)
    else:
        failure_reasons = list(_DEFAULT_FAILURE_REASONS_A)
    for required_reason in ("invalid_candidate", "scorer_failed", "timeout"):
        if required_reason not in failure_reasons:
            failure_reasons.append(required_reason)

    raw_public_fields = scoring_profile.get("public_fields")
    metric_keys = _dedupe_str_list(raw_public_fields) if isinstance(raw_public_fields, list) else [metric]
    if metric not in metric_keys:
        metric_keys.insert(0, metric)

    raw_entrypoint = task_spec.get("verifier_entrypoint")
    if isinstance(raw_entrypoint, list) and raw_entrypoint and all(isinstance(x, str) for x in raw_entrypoint):
        verifier_entrypoint = list(raw_entrypoint)
    elif oracle_engine == "struct":
        verifier_entrypoint = ["python3", "/opt/bench/grade_struct.py"]
    else:
        verifier_entrypoint = ["python3", "/opt/bench/ldm_grade.py"]

    asset_relpath = task_spec.get("asset_relpath")
    if not asset_relpath:
        if oracle_engine == "struct" and task_spec.get("target_id"):
            asset_relpath = f"struct/{task_spec['target_id']}"
        elif task_spec.get("antigen_id"):
            asset_relpath = f"absolut/{task_spec['antigen_id']}"
        else:
            raise ValueError(f"cannot determine asset_relpath for task {resolved_task_id!r}")
    asset_relpath = str(asset_relpath)

    out_root = Path(out_dir).expanduser().resolve()
    case_dir = out_root / resolved_task_id
    _assert_no_symlink_chain(case_dir, out_root, label="destination case directory")
    if not skip_collision_check:
        _check_case_id_collision(out_root, resolved_task_id)
    dest_public_dir = case_dir / "public"
    dest_verifier_dir = case_dir / "verifier"
    if dest_public_dir.is_symlink():
        raise ValueError(f"symlink forbidden in destination public directory: {dest_public_dir}")
    if dest_verifier_dir.is_symlink():
        raise ValueError(f"symlink forbidden in destination verifier directory: {dest_verifier_dir}")
    if (case_dir / "case.yaml").is_symlink():
        raise ValueError(f"symlink forbidden in destination case.yaml: {case_dir / 'case.yaml'}")
    if (dest_verifier_dir / "task_spec.json").is_symlink():
        raise ValueError(f"symlink forbidden in destination task_spec.json: {dest_verifier_dir / 'task_spec.json'}")
    if dest_public_dir.exists():
        _assert_no_symlink_tree(dest_public_dir, label="destination public directory")
    _assert_replaceable_case_dir(case_dir, resolved_task_id)

    declared_public_files = public_spec["public_files"] if "public_files" in public_spec else _UNSET
    # Pre-validate declared_public_files and payload symlinks before creating staging dirs.
    if declared_public_files is not _UNSET:
        if not isinstance(declared_public_files, list) or not all(
            isinstance(x, str) and x.strip() for x in declared_public_files
        ):
            raise ValueError(f"invalid public_spec.public_files: {declared_public_files!r}")

    assets_root_path = Path(assets_root).expanduser().resolve()
    resolved_asset_path = _resolve_contained_relpath(
        assets_root_path,
        asset_relpath,
        label=f"asset_relpath for task {resolved_task_id!r}",
    )
    final_task_spec_path = dest_verifier_dir / "task_spec.json"
    static_ro_mounts: list[dict[str, str]] = [
        {"source": str(resolved_asset_path), "target": "/assets/current"},
        {"source": str(final_task_spec_path.resolve()), "target": "/verifier/task_spec.json"},
    ]
    if oracle_engine == "struct" and models_root is not None:
        static_ro_mounts.append({
            "source": str(_resolve_esmfold_mount(Path(models_root))),
            "target": "/models/esmfold2",
        })

    raw_timeout = task_spec.get("timeout_sec")
    timeout_sec = (
        int(math.ceil(float(raw_timeout)))
        if raw_timeout is not None
        else _default_timeout_sec(oracle_engine, task_spec, public_spec)
    )
    scorer_cfg: dict[str, Any] = {
        "argv": [
            *verifier_entrypoint,
            "--task-spec",
            "/verifier/task_spec.json",
            "--asset-dir",
            "/assets/current",
            "--candidate",
            "{candidate}",
            "--report",
            "{report}",
        ],
        "static_ro_mounts": static_ro_mounts,
        "infra_exit_codes": [2],
        "timeout_sec": timeout_sec,
        "threads": int(task_spec.get("cpus") or (8 if oracle_engine == "struct" else 2)),
        "memory_gb": int(task_spec.get("memory_gb") or (48 if oracle_engine == "struct" else 8)),
        "pids_limit": int(task_spec.get("pids_limit") or (512 if oracle_engine == "struct" else 128)),
    }
    if oracle_engine == "struct":
        scorer_cfg["tmpfs_mb"] = 4096
        scorer_cfg["tmpfs_exec"] = True

    raw_gpus = task_spec.get("gpus")
    task_gpus = int(raw_gpus) if raw_gpus is not None else (1 if oracle_engine == "struct" else 0)
    if task_gpus > 0 and gpu is not None and gpu is not False and gpu != 0:
        scorer_cfg["gpu"] = gpu

    is_variable_length = (
        oracle_engine == "struct"
        or task_family in ("M", "V")
        or ("min_length" in constraints and "max_length" in constraints and "length" not in constraints)
    )
    if is_variable_length:
        min_length = int(constraints.get("min_length", 100 if task_family == "V" else 40))
        max_length = int(constraints.get("max_length", 150 if task_family == "V" else 100))
        enc_params: dict[str, Any] = {
            "mode": "variable_length",
            "representation": "spectrum_v2",
            "seq_key": candidate_key,
            "min_length": min_length,
            "max_length": max_length,
        }
        for ckey in _FORWARDED_CONSTRAINT_KEYS:
            if ckey in constraints and constraints[ckey] is not None:
                enc_params[ckey] = constraints[ckey]
        bo_cfg: dict[str, Any] = {
            "encoder": {
                "name": "ProteinSequenceEncoder",
                "version": f"bio-harbor-{task_family.lower()}-varlen-v2",
                "params": enc_params,
            },
            "gp": {
                "kernel": "additive_tanimoto_matern52",
                "feature_scale_floor": 0.2,
                "min_fit": 2,
            },
            "selector": {
                "name": "ucb_kb",
                "beta": float(selector_beta),
                "pool_size": int(pool_size),
                "k": int(selector_k),
                "seed": int(selector_seed),
            },
        }
    else:
        fixed_length = int(constraints.get("length", 11))
        enc_params: dict[str, Any] = {
            "mode": "fixed",
            "seq_key": candidate_key,
            "length": fixed_length,
        }
        for ckey in _FORWARDED_CONSTRAINT_KEYS:
            if ckey in constraints and constraints[ckey] is not None:
                enc_params[ckey] = constraints[ckey]
        bo_cfg = {
            "encoder": {
                "name": "ProteinSequenceEncoder",
                "version": f"bio-harbor-{task_family.lower()}-{candidate_key}-{fixed_length}-v1",
                "params": enc_params,
            },
            "gp": {
                "kernel": "additive_cat_matern52",
                "feature_scale_floor": 0.2,
                "min_fit": 2,
            },
            "selector": {
                "name": "ucb_kb",
                "beta": float(selector_beta),
                "pool_size": int(pool_size),
                "k": int(selector_k),
                "seed": int(selector_seed),
            },
        }

    target_group_id = _resolve_consistent_field(
        task_id=resolved_task_id,
        field_name="target_group_id",
        values=[
            ("task_spec.json", task_spec.get("target_group_id")),
            ("catalog.jsonl", catalog_row.get("target_group_id")),
            ("public_spec.json", public_spec.get("target_group_id")),
        ],
        lower=False,
        reject_empty=True,
    )
    resolved_tool_profile = _resolve_consistent_field(
        task_id=resolved_task_id,
        field_name="tool_profile",
        values=[
            ("task_spec.json", task_spec.get("tool_profile")),
            ("catalog.jsonl", catalog_row.get("tool_profile")),
            ("public_spec.json", public_spec.get("tool_profile")),
        ],
        lower=False,
        reject_empty=True,
    )
    resolved_public_structure_mode = _resolve_consistent_field(
        task_id=resolved_task_id,
        field_name="public_structure_mode",
        values=[
            ("task_spec.json", task_spec.get("public_structure_mode")),
            ("catalog.jsonl", catalog_row.get("public_structure_mode")),
            ("public_spec.json", public_spec.get("public_structure_mode")),
        ],
        lower=True,
        reject_empty=True,
    )
    if resolved_tool_profile == "tools-design-v1":
        if resolved_public_structure_mode not in _DESIGN_PUBLIC_STRUCTURE_MODES:
            raise ValueError(
                f"task {resolved_task_id!r} with tool_profile='tools-design-v1' requires "
                f"public_structure_mode in {sorted(_DESIGN_PUBLIC_STRUCTURE_MODES)}, "
                f"got {resolved_public_structure_mode!r}"
            )
        if candidate_key != "sequence":
            raise ValueError(
                f"task {resolved_task_id!r} with tool_profile='tools-design-v1' requires "
                f"candidate_key='sequence', got {candidate_key!r}"
            )
    metadata: dict[str, Any] = {
        "task_id": resolved_task_id,
        "task_family": task_family,
        "oracle_engine": oracle_engine,
        "candidate_format": candidate_format,
        "verifier_entrypoint": verifier_entrypoint,
        "asset_relpath": asset_relpath,
        "failure_reasons": list(failure_reasons),
        "reward_contract_version": reward_contract_version,
    }
    if target_group_id is not None:
        metadata["target_group_id"] = target_group_id
    if resolved_tool_profile is not None:
        metadata["tool_profile"] = resolved_tool_profile
    if resolved_public_structure_mode is not None:
        metadata["public_structure_mode"] = resolved_public_structure_mode
    if task_family == "V" or task_spec.get("vhh_check"):
        metadata["scaffold"] = "vhh"
    if reward_contract_version == 2:
        metadata["invalid_reward"] = invalid_reward
    if split_norm is not None:
        metadata["split"] = split_norm
    if scientific_status is not None:
        metadata["scientific_status"] = scientific_status
    if policy_version is not None:
        metadata["public_policy_version"] = policy_version
    if not production_eligible:
        metadata["production_eligible"] = False
    for key in _NEUTRAL_METADATA_KEYS:
        if key in metadata:
            continue
        val = _first_non_empty(task_spec.get(key), catalog_row.get(key), public_spec.get(key))
        if val is not None:
            metadata[key] = val
    for extra_key in ("asset_id", "target_id", "antigen_id", "verification_level"):
        val = _first_non_empty(task_spec.get(extra_key), catalog_row.get(extra_key), public_spec.get(extra_key))
        if val is not None:
            metadata[extra_key] = val

    verifier_image = str(
        _first_non_empty(
            task_spec.get("verifier_image"),
            catalog_row.get("verifier_image"),
            "bio-verifier-struct:v1" if oracle_engine == "struct" else "bio-verifier-absolut:v1",
        )
    ).strip()
    default_agent_image = "bio-agent:v2" if resolved_tool_profile == "tools-design-v1" else "bio-agent:v1"
    resolved_agent_image = (
        str(agent_image).strip()
        if agent_image is not None and str(agent_image).strip()
        else str(
            _first_non_empty(
                task_spec.get("agent_image"),
                catalog_row.get("agent_image"),
                default_agent_image,
            )
        ).strip()
    )
    if not verifier_image or not resolved_agent_image:
        raise ValueError(f"agent and verifier images must be non-empty for task {resolved_task_id!r}")
    if resolved_agent_image == verifier_image:
        raise ValueError(
            f"agent image must be distinct from verifier image for task {resolved_task_id!r}: "
            f"{resolved_agent_image!r}"
        )

    out_root.mkdir(parents=True, exist_ok=True)
    stage_dir = out_root / f".{resolved_task_id}.stage-{uuid.uuid4().hex[:8]}"
    stage_public_dir = stage_dir / "public"
    stage_verifier_dir = stage_dir / "verifier"
    try:
        stage_public_dir.mkdir(parents=True, exist_ok=False)
        stage_verifier_dir.mkdir(parents=True, exist_ok=False)
        public_files = _copy_public_payload(
            payload_dir,
            stage_public_dir,
            task_dir=task_dir,
            policy_version=policy_version,
            declared_public_files=declared_public_files,
            public_structure_mode=resolved_public_structure_mode,
        )
        if resolved_tool_profile == "tools-design-v1":
            if policy_version is not None and policy_version >= 6 and resolved_public_structure_mode != "target_only_cif":
                raise ValueError(
                    f"task {resolved_task_id!r} under public_policy_version={policy_version} requires "
                    f"public_structure_mode='target_only_cif', got {resolved_public_structure_mode!r}"
                )
            if "target.cif" not in public_files:
                raise ValueError(
                    f"task {resolved_task_id!r} with tool_profile='tools-design-v1' requires "
                    "public file 'target.cif' in payload/public_files"
                )
            _validate_target_only_cif(
                stage_public_dir / "target.cif",
                public_spec,
                task_id=resolved_task_id,
                policy_version=policy_version,
            )
        shutil.copyfile(instruction_src, stage_public_dir / "task.md")
        task_md_path = stage_public_dir / "task.md"
        # Preserve audited upstream instruction.md verbatim except deterministic path rewrite
        # (/workspace/inputs/<file> -> /workspace/inputs/public/<file>); never inject unaudited addenda (H4).
        task_md_text = _rewrite_public_input_paths(task_md_path.read_text(encoding="utf-8"), public_files)
        if policy_version is not None and policy_version >= 6:
            instr_norm = task_md_text.replace("\r\n", "\n")
            instr_scan_text = instr_norm
            if resolved_tool_profile == "tools-design-v1" and task_family in ("M", "V"):
                cli_block = TOOLS_DESIGN_V1_CLI_SECTION.strip("\n")
                cli_count = instr_norm.count(cli_block)
                if cli_count > 1:
                    raise ValueError(
                        f"materialized public/task.md for task {resolved_task_id!r} contains "
                        "duplicate audited bio-tool CLI section"
                    )
                if cli_count == 1:
                    instr_scan_text = instr_norm.replace(cli_block, "", 1)
            lowered_md = instr_scan_text.lower()
            for term in PARTIAL_BLACKBOX_FORBIDDEN_PHRASES:
                if term in lowered_md:
                    raise ValueError(
                        f"materialized public/task.md for task {resolved_task_id!r} contains "
                        f"forbidden v6 disclosure term {term!r}"
                    )
        task_md_path.write_text(task_md_text, encoding="utf-8")
        stage_task_spec_path = stage_verifier_dir / "task_spec.json"
        shutil.copyfile(task_spec_src, stage_task_spec_path)
        stage_task_spec_path.chmod(0o644)
        for d in (stage_dir, stage_public_dir, stage_verifier_dir):
            d.chmod(0o755)
        for pub_item in stage_public_dir.rglob("*"):
            pub_item.chmod(0o755 if pub_item.is_dir() else 0o644)

        case_doc: dict[str, Any] = {
            "case_id": resolved_task_id.lower(),
            "version": str(_first_non_null(task_spec.get("template_version"), "1")),
            "backend": "discovery_bench",
            "metric": metric,
            "direction": direction,
            "candidate": {
                "format": candidate_format,
                "suffixes": [".json"],
                "max_bytes": max_bytes,
                "submit_max": int(submit_max),
            },
            "images": {
                "scorer": verifier_image,
                "agent": resolved_agent_image,
            },
            "scorer": scorer_cfg,
            "bo": bo_cfg,
            "reward": {"utility": "improvement_over_incumbent"},
            "public": {
                "instruction": "public/task.md",
                "files": public_files,
                "metric_keys": metric_keys,
                "failure_reasons": failure_reasons,
            },
            "campaign": {
                "rounds": int(rounds),
                "leaves": int(leaves),
            },
            "metadata": metadata,
        }

        case_yaml_path = stage_dir / "case.yaml"
        case_yaml_path.write_text(
            yaml.safe_dump(case_doc, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        case_yaml_path.chmod(0o644)
        # Validate the staged case YAML against CaseConfig invariants before replacing any live case.
        CaseConfig.load(stage_dir, m=1)
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise
    return stage_dir, case_dir


def import_bio_harbor_task(
    suite_dir: str | Path,
    task_id: str,
    out_dir: str | Path,
    *,
    assets_root: str | Path,
    models_root: str | Path | None = None,
    gpu: int | str | None = None,
    rounds: int = 10,
    leaves: int = 4,
    submit_max: int = 32,
    pool_size: int = 128,
    selector_k: int = 32,
    selector_beta: float = 2.0,
    selector_seed: int = 0,
    agent_image: str | None = None,
    catalog_row: dict[str, Any] | None = None,
    manifest: dict[str, Any] | None = None,
    include_non_production: bool = False,
    skip_split_check: bool = False,
    scorer_specs_dir: str | Path | None = None,
    require_checksums: bool = False,
) -> Path:
    """Import one Bio-Harbor task atomically into an LDM-RL ``discovery_bench`` case directory."""
    suite_root = Path(suite_dir).expanduser().resolve()
    _verify_suite_sha256sums(suite_root, required=require_checksums)
    out_root = Path(out_dir).expanduser().resolve()
    with _lock_out_dir(out_root):
        stage_dir, case_dir = _prepare_and_stage_task(
            suite_dir,
            task_id,
            out_root,
            assets_root=assets_root,
            models_root=models_root,
            gpu=gpu,
            rounds=rounds,
            leaves=leaves,
            submit_max=submit_max,
            pool_size=pool_size,
            selector_k=selector_k,
            selector_beta=selector_beta,
            selector_seed=selector_seed,
            agent_image=agent_image,
            catalog_row=catalog_row,
            manifest=manifest,
            include_non_production=include_non_production,
            skip_split_check=skip_split_check,
            scorer_specs_dir=scorer_specs_dir,
        )
        staged_manifests: list[tuple[Path, Path]] = []
        try:
            if _has_existing_manifests(out_root):
                staged_manifests = _stage_suite_manifests(out_root, [(stage_dir, case_dir)])
        except Exception:
            for stage_file, _ in staged_manifests:
                with contextlib.suppress(OSError):
                    stage_file.unlink()
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise
        _commit_staged_cases([(stage_dir, case_dir)], staged_manifests)
    return case_dir


def _has_existing_manifests(out_root: Path) -> bool:
    if not out_root.is_dir():
        return False
    return any((out_root / fname).exists() or (out_root / fname).is_symlink() for fname in _MANIFEST_FILENAMES)


def _stage_suite_manifests(
    out_root: Path,
    staged_cases: list[tuple[Path, Path]],
    *,
    strict_current_only: bool = True,
) -> list[tuple[Path, Path]]:
    all_lines: list[str] = []
    train_lines: list[str] = []
    eval_lines: list[str] = []
    train_base_lines: list[str] = []
    eval_base_lines: list[str] = []
    train_design_lines: list[str] = []
    eval_design_lines: list[str] = []
    by_family: dict[str, list[str]] = {"a": [], "m": [], "v": []}
    staged_by_name = {case_dir.name: (stage_dir, case_dir) for stage_dir, case_dir in staged_cases}
    view: dict[str, tuple[Path, Path]] = {}
    if not strict_current_only and out_root.is_dir():
        for child in sorted(out_root.iterdir()):
            if child.is_symlink() or not child.is_dir() or child.name.startswith(".") or child.name in staged_by_name:
                continue
            cy = child / "case.yaml"
            if cy.is_symlink():
                raise ValueError(f"symlink forbidden for existing case.yaml: {cy}")
            if cy.is_file():
                view[child.name] = (child, child)
    view.update(staged_by_name)
    for name in sorted(view):
        read_dir, final_dir = view[name]
        read_yaml = read_dir / "case.yaml"
        final_yaml = (final_dir / "case.yaml").resolve()
        doc = yaml.safe_load(read_yaml.read_text(encoding="utf-8")) or {}
        meta = doc.get("metadata") if isinstance(doc, dict) else {}
        if not isinstance(meta, dict):
            meta = {}
        line = str(final_yaml)
        all_lines.append(line)
        split_val = str(meta.get("split") or "").strip().lower()
        sci_val = str(meta.get("scientific_status") or "").strip().lower()
        prof_val = str(meta.get("tool_profile") or "").strip()
        if split_val == "train":
            train_lines.append(line)
        elif split_val == "eval":
            eval_lines.append(line)
        # Profile-by-split primary manifests always exclude diagnostic quarantined tasks (M4).
        if sci_val != "quarantined":
            is_design = prof_val == "tools-design-v1"
            if split_val == "train":
                (train_design_lines if is_design else train_base_lines).append(line)
            elif split_val == "eval":
                (eval_design_lines if is_design else eval_base_lines).append(line)
        fam_val = str(meta.get("task_family") or name[:1]).strip().lower()
        if fam_val in by_family:
            by_family[fam_val].append(line)

    if out_root.is_symlink():
        raise ValueError(f"symlink forbidden for manifest directory: {out_root}")
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "total": len(all_lines),
        "splits": {"train": len(train_lines), "eval": len(eval_lines)},
        "profile_splits": {
            "train_base": len(train_base_lines),
            "eval_base": len(eval_base_lines),
            "train_design": len(train_design_lines),
            "eval_design": len(eval_design_lines),
        },
        "families": {k.upper(): len(v) for k, v in by_family.items()},
        "manifests": {
            "all": str((out_root / "all_cases.txt").resolve()),
            "train": str((out_root / "train_cases.txt").resolve()),
            "eval": str((out_root / "eval_cases.txt").resolve()),
            "train_base": str((out_root / "train_base_cases.txt").resolve()),
            "eval_base": str((out_root / "eval_base_cases.txt").resolve()),
            "train_design": str((out_root / "train_design_cases.txt").resolve()),
            "eval_design": str((out_root / "eval_design_cases.txt").resolve()),
            "family_a": str((out_root / "family_a_cases.txt").resolve()),
            "family_m": str((out_root / "family_m_cases.txt").resolve()),
            "family_v": str((out_root / "family_v_cases.txt").resolve()),
        },
    }
    outputs = [
        ("all_cases.txt", "\n".join(all_lines) + ("\n" if all_lines else "")),
        ("train_cases.txt", "\n".join(train_lines) + ("\n" if train_lines else "")),
        ("eval_cases.txt", "\n".join(eval_lines) + ("\n" if eval_lines else "")),
        ("train_base_cases.txt", "\n".join(train_base_lines) + ("\n" if train_base_lines else "")),
        ("eval_base_cases.txt", "\n".join(eval_base_lines) + ("\n" if eval_base_lines else "")),
        ("train_design_cases.txt", "\n".join(train_design_lines) + ("\n" if train_design_lines else "")),
        ("eval_design_cases.txt", "\n".join(eval_design_lines) + ("\n" if eval_design_lines else "")),
        ("family_a_cases.txt", "\n".join(by_family["a"]) + ("\n" if by_family["a"] else "")),
        ("family_m_cases.txt", "\n".join(by_family["m"]) + ("\n" if by_family["m"] else "")),
        ("family_v_cases.txt", "\n".join(by_family["v"]) + ("\n" if by_family["v"] else "")),
        ("manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n"),
    ]
    for fname, _ in outputs:
        target = out_root / fname
        if target.is_symlink():
            raise ValueError(f"symlink forbidden for manifest output: {target}")
        if target.exists() and not target.is_file():
            raise ValueError(f"non-file destination forbidden for manifest output: {target}")

    staged_files: list[tuple[Path, Path]] = []
    tag = uuid.uuid4().hex[:8]
    try:
        for fname, content in outputs:
            target = out_root / fname
            stage_file = out_root / f".{fname}.stage-{tag}"
            stage_file.write_text(content, encoding="utf-8")
            stage_file.chmod(0o644)
            staged_files.append((stage_file, target))
    except Exception:
        for stage_file, _ in staged_files:
            with contextlib.suppress(OSError):
                stage_file.unlink()
        raise
    return staged_files


def import_bio_harbor_suite(
    suite_dir: str | Path,
    out_dir: str | Path,
    *,
    assets_root: str | Path,
    models_root: str | Path | None = None,
    gpu: int | str | None = None,
    task_ids: list[str] | None = None,
    split: str | None = None,
    families: list[str] | tuple[str, ...] | None = None,
    include_quarantined: bool = False,
    include_calibration_pending: bool = False,
    include_non_production: bool = False,
    write_manifests: bool = False,
    merge_existing_manifests: bool = False,
    scorer_specs_dir: str | Path | None = None,
    require_checksums: bool = False,
    **kwargs: Any,
) -> list[Path]:
    """Import a single- or multi-family Bio-Harbor suite into LDM-RL cases."""
    suite_root = Path(suite_dir).expanduser().resolve()
    specs_dir_path = Path(scorer_specs_dir).expanduser().resolve() if scorer_specs_dir is not None else None
    split_filter: str | None = None
    if split is not None and str(split).strip().lower() not in ("", "all"):
        split_filter = str(split).strip().lower()
        if split_filter not in ("train", "eval"):
            raise ValueError(f"invalid split filter {split!r} (expected train, eval, or all)")

    allowed_families: set[str] | None = None
    if families is not None:
        allowed_families = set()
        for f in families:
            code = _FAMILY_NAME_MAP.get(str(f).strip().lower())
            if code is None:
                raise ValueError(f"unknown family filter: {f!r}")
            allowed_families.add(code)
    sub_roots = _discover_suite_roots(suite_root, families=families)
    requested_ids = {_validate_task_id(t) for t in task_ids} if task_ids is not None else None
    discovered_entries: list[tuple[Path, str, dict[str, Any], dict[str, Any]]] = []
    suite_manifests: dict[Path, dict[str, Any]] = {}
    seen_task_ids: set[str] = set()

    for sub_root in sub_roots:
        _verify_suite_sha256sums(sub_root, required=require_checksums)
        catalog = _load_catalog(sub_root)
        manifest = _load_manifest(sub_root)
        suite_manifests[sub_root] = manifest
        if catalog:
            candidates = sorted(catalog.keys())
        else:
            tasks_root = sub_root / "tasks"
            _assert_no_symlink_chain(tasks_root, sub_root, label="Harbor tasks directory")
            candidates = []
            for entry in sorted(tasks_root.iterdir()):
                if entry.is_symlink():
                    raise ValueError(f"symlink forbidden for Harbor task directory: {entry}")
                if entry.is_dir() and not entry.name.startswith("."):
                    candidates.append(_validate_task_id(entry.name))
        for tid in candidates:
            if tid in seen_task_ids:
                raise ValueError(f"duplicate task_id {tid!r} across suite roots under {suite_root}")
            seen_task_ids.add(tid)
            discovered_entries.append((sub_root, tid, catalog.get(tid) or {}, manifest))

    if requested_ids is not None:
        missing = sorted(requested_ids - seen_task_ids)
        if missing:
            raise FileNotFoundError(f"requested task_id(s) not found in {suite_root}: {missing}")

    verified_spec_entries: dict[str, dict[str, Any]] | None = None
    if specs_dir_path is not None:
        for sr_manifest in suite_manifests.values():
            verified_spec_entries = _validate_scorer_specs_manifest(
                specs_dir_path,
                suite_manifest=sr_manifest,
            )

    # First validate intra-suite split consistency across ALL discovered tasks (even when task_ids is set).
    _validate_entries_split_consistency(
        [(sr, tid, crow) for sr, tid, crow, _ in discovered_entries],
        out_dir=None,
        scorer_specs_dir=specs_dir_path,
        suite_manifests=suite_manifests,
        verified_manifest_entries=verified_spec_entries,
    )

    seen_case_ids: dict[str, str] = {}
    for _, tid, _, _ in discovered_entries:
        norm = tid.lower()
        prev_tid = seen_case_ids.get(norm)
        if prev_tid is not None and prev_tid != tid:
            raise ValueError(f"normalized case_id collision {norm!r} between {prev_tid!r} and {tid!r}")
        seen_case_ids[norm] = tid

    all_entries = (
        [entry for entry in discovered_entries if entry[1] in requested_ids]
        if requested_ids is not None
        else discovered_entries
    )

    # Apply governance/split filtering uniformly (even when explicit task_ids are passed).
    selected_entries: list[tuple[Path, str, dict[str, Any], dict[str, Any]]] = []
    for sr, tid, crow, manifest in all_entries:
        task_dir = sr / "tasks" / tid
        _assert_no_symlink_chain(task_dir, sr, label="Harbor task directory")
        task_spec_path = _resolve_scorer_spec_path(
            task_dir,
            sr,
            tid,
            specs_dir_path,
            suite_manifest=manifest,
            verified_manifest_entries=verified_spec_entries,
            expected_task_digest=str(crow.get("task_digest") or "").strip() or None,
        )
        task_spec = _load_json(task_spec_path)
        _validate_declared_task_id(task_spec, tid)
        pub_path = task_dir / "environment" / "payload" / "public_spec.json"
        _assert_no_symlink_chain(pub_path, sr, label="Harbor public_spec.json")
        public_spec = _load_json(pub_path) if pub_path.is_file() else {}
        t_split, sci_status, prod_ok = _extract_task_governance(
            task_id=tid,
            task_spec=task_spec,
            public_spec=public_spec,
            catalog_row=crow,
        )
        if split_filter is not None and t_split != split_filter:
            continue
        if allowed_families is not None:
            t_family = str(
                _first_non_empty(
                    task_spec.get("task_family"),
                    public_spec.get("task_family"),
                    crow.get("task_family"),
                    tid[:1],
                )
            ).strip().upper()
            if t_family not in allowed_families:
                continue
        if not prod_ok and not include_non_production:
            continue
        if sci_status == "quarantined" and not include_quarantined:
            continue
        if sci_status == "calibration_pending" and not include_calibration_pending:
            continue
        selected_entries.append((sr, tid, crow, manifest))

    out_root = Path(out_dir).expanduser().resolve()
    with _lock_out_dir(out_root):
        # Validate incremental cross-batch leakage against existing out_dir using ONLY entries
        # that will actually be written/overwritten, so filtered-out old tasks cannot hide a leak.
        _validate_entries_split_consistency(
            [(sr, tid, crow) for sr, tid, crow, _ in selected_entries],
            out_dir=out_root,
            scorer_specs_dir=specs_dir_path,
            suite_manifests=suite_manifests,
            verified_manifest_entries=verified_spec_entries,
        )

        existing_owners = _load_existing_case_id_owners(out_root)
        for _, tid, _, _ in selected_entries:
            _check_case_id_collision(out_root, tid, existing_owners=existing_owners)

        staged: list[tuple[Path, Path]] = []
        staged_manifests: list[tuple[Path, Path]] = []
        try:
            for sr, tid, crow, manifest in selected_entries:
                staged.append(
                    _prepare_and_stage_task(
                        sr,
                        tid,
                        out_root,
                        assets_root=assets_root,
                        models_root=models_root,
                        gpu=gpu,
                        catalog_row=crow,
                        manifest=manifest,
                        include_non_production=include_non_production,
                        skip_split_check=True,
                        skip_collision_check=True,
                        scorer_specs_dir=specs_dir_path,
                        verified_manifest_entries=verified_spec_entries,
                        **kwargs,
                    )
                )
            if write_manifests or _has_existing_manifests(out_root):
                staged_manifests = _stage_suite_manifests(
                    out_root,
                    staged,
                    strict_current_only=not merge_existing_manifests,
                )
        except Exception:
            for stage_file, _ in staged_manifests:
                with contextlib.suppress(OSError):
                    stage_file.unlink()
            for stage_dir, _ in staged:
                shutil.rmtree(stage_dir, ignore_errors=True)
            raise

        _commit_staged_cases(staged, staged_manifests)
    return [case_dir for _, case_dir in staged]


def _parse_gpu_cli(value: str | None) -> int | str | None:
    if value is None:
        return None
    if value.strip() == "0" and value == "0":
        # Treat CLI --gpu 0 as device 0 string (pass --gpu none/off to disable GPU).
        return "0"
    if value.strip().lower() in ("none", "off", "false"):
        return 0
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True, help="Bio-Harbor single- or multi-family suite directory")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for materialized LDM-RL cases")
    parser.add_argument("--assets-root", type=Path, required=True, help="Host root containing absolut/ and/or struct/ assets")
    parser.add_argument("--models-root", type=Path, default=None, help="Host root containing esmfold2/ snapshot (for M/V)")
    parser.add_argument("--scorer-specs-dir", type=Path, default=None, help="Operator-only directory containing unpacked <family>/<TASK_ID>/scorer_spec.json from runtime/v8.1.0/")
    parser.add_argument("--require-checksums", action="store_true", help="Fail if suite SHA256SUMS is missing")
    parser.add_argument("--task-id", action="append", default=None, help="Specific task ID(s) to import")
    parser.add_argument("--split", choices=("train", "eval", "all"), default="all", help="Optional split filter")
    parser.add_argument("--family", action="append", dest="families", default=None, help="Optional family filter (A, M, V, or dir name)")
    parser.add_argument("--include-quarantined", action="store_true", help="Include diagnostic quarantined tasks")
    parser.add_argument("--include-calibration-pending", action="store_true", help="Include calibration_pending tasks")
    parser.add_argument("--include-non-production", action="store_true", help="Include tasks with production_eligible=false")
    parser.add_argument("--agent-image", default=None, help="Override agent Docker image in generated case.yaml")
    parser.add_argument("--rounds", type=int, default=10, help="Campaign rounds written into case.yaml")
    parser.add_argument("--leaves", type=int, default=4, help="Campaign leaves written into case.yaml")
    parser.add_argument("--submit-max", type=int, default=32, help="Max candidates submitted per episode")
    parser.add_argument("--pool-size", type=int, default=128, help="Selector pool size written into case.yaml")
    parser.add_argument("--selector-k", type=int, default=32, help="Selector batch size k written into case.yaml")
    parser.add_argument("--write-manifests", action="store_true", help="Write manifest.json and *_cases.txt files in --out")
    parser.add_argument("--gpu", default=None, help="GPU specification for GPU tasks (e.g. '4', 'device=4', 'all', 'none')")
    args = parser.parse_args(argv)

    gpu_val = _parse_gpu_cli(args.gpu)
    common_kwargs: dict[str, Any] = {
        "assets_root": args.assets_root,
        "models_root": args.models_root,
        "gpu": gpu_val,
        "rounds": args.rounds,
        "leaves": args.leaves,
        "submit_max": args.submit_max,
        "pool_size": args.pool_size,
        "selector_k": args.selector_k,
        "agent_image": args.agent_image,
        "include_non_production": args.include_non_production,
    }
    case_dirs = import_bio_harbor_suite(
        args.suite,
        args.out,
        task_ids=args.task_id,
        split=None if args.split == "all" else args.split,
        families=args.families,
        include_quarantined=args.include_quarantined,
        include_calibration_pending=args.include_calibration_pending,
        write_manifests=args.write_manifests,
        scorer_specs_dir=args.scorer_specs_dir,
        require_checksums=args.require_checksums,
        **common_kwargs,
    )
    print(json.dumps({"imported": [str(p) for p in case_dirs]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
