#!/usr/bin/env python3
"""Sync Discovery-Bench 36-task (final_human) public views, case.yaml files, and registry.yaml.

Downloads or copies only ``final_human/tasks/<ID>/environment/payload/*`` and
``final_human/tasks/<ID>/instruction.md`` (written as ``public/task.md``) from the
pinned HuggingFace commit, rewrites ``/opt/bench/<file>`` and
``/workspace/<public_file>`` paths to ``/workspace/inputs/public/<file>``,
scrubs all disclosed Oracle incumbent/frontier anchors and legacy batch
instructions, validates zero verifier/incumbent leakage, and generates
declarative ``case.yaml`` and ``registry.yaml`` manifests for all 36 tasks.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import math
import os
import re
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import yaml

HF_REPO = "Disvovery-Bench/Discovery-Bench"
HF_COMMIT = "2fc53468459495934262eacd8d7f912722d8aca3"
AGENT_IMAGE = "ldmrl-db-agent:v1"

SCORER_IMAGES = {
    "S1": "ldmrl-scorer-pysci-core:v3",
    "S2": "ldmrl-scorer-phys-heavy:v3",
    "S3": "ldmrl-scorer-ubuntu-sim:v2",
    "S4": "ldmrl-scorer-dafoam:v2",
}

FORBIDDEN_NAMES = frozenset({
    "score.py",
    "batch_score.py",
    "verify.py",
    "incumbent.json",
    "benchmark.json",
    "test.sh",
    "oracle_verification.json",
})
FORBIDDEN_PARTS = frozenset({"_verifier_refs", "verifier_env", "tests"})

_OPT_BENCH_RE = re.compile(r"/opt/bench/([A-Za-z0-9_./-]+)")
_WORKSPACE_REF_RE = re.compile(r"/workspace/([A-Za-z0-9_./-]+)")
_WORKSPACE_KEEP_PREFIXES = ("inputs/", "candidate.json", "candidates")

_BATCH_ENVELOPE_FORBIDDEN_RE = re.compile(
    r"(?:sole (?:field|key)\s+`?candidates`?"
    r"|single (?:key|field)\s+`?candidates`?"
    r"|one field,\s+`?candidates`?"
    r"|containing only\s+`?candidates`?"
    r"|candidates array of\s+(?:eight|32)"
    r"|array of (?:exactly )?32 (?:objects|candidates)"
    r"|list of (?:exactly )?32 plans"
    r"|/workspace/candidates\.json"
    r'|use\s+`?\{"candidates"\s*:\s*\[)',
    re.IGNORECASE,
)

# Exact per-task replacements removing legacy batch {"candidates": [...]} / candidates.json
# instructions so every task.md specifies ldm-rl's single-candidate-per-file submission contract.
_DMTA_BATCH_OLD = (
    "Write `/workspace/candidate.json` (or in multi-candidate DMTA rounds, "
    "`/workspace/candidates.json` as requested by the round prompt):"
)
_DMTA_BATCH_NEW = (
    "Write one UTF-8 JSON file per candidate containing **one single design object** directly "
    "(do **not** wrap designs in a batch file or a `{\"candidates\": [...]}` array envelope; "
    "submit multiple separate single-candidate `.json` files via `submit_candidates`):"
)

_SUBMISSION_REWRITES: dict[str, tuple[tuple[str, str], ...]] = {
    "D525": (
        (
            "Write UTF-8 JSON to `/workspace/candidate.json` (or `/workspace/candidates/` in multi-candidate mode) "
            "using the sole key `\"sequence\"`: `{\"sequence\": \"<119-nt RNA string>\"}`. Use documented keys only.",
            "Write one UTF-8 JSON file per candidate containing **one single design object** directly using the sole "
            "key `\"sequence\"`: `{\"sequence\": \"<119-nt RNA string>\"}`. Use documented keys only and do **not** "
            "wrap designs in a `{\"candidates\": [...]}` array envelope; submit multiple separate single-design "
            "`.json` files via `submit_candidates`.",
        ),
    ),
    "D526": (
        (
            "Write UTF-8 JSON to `/workspace/candidate.json` (or `/workspace/candidates/` in multi-candidate mode) "
            "using the sole key `\"sequence\"`: `{\"sequence\": \"<123-nt RNA string>\"}`. Use documented keys only.",
            "Write one UTF-8 JSON file per candidate containing **one single design object** directly using the sole "
            "key `\"sequence\"`: `{\"sequence\": \"<123-nt RNA string>\"}`. Use documented keys only and do **not** "
            "wrap designs in a `{\"candidates\": [...]}` array envelope; submit multiple separate single-design "
            "`.json` files via `submit_candidates`.",
        ),
    ),
    "D560": (
        (
            "Write UTF-8 JSON to `/workspace/candidate.json` (or `/workspace/candidates/` in multi-candidate mode) "
            "containing an object with exact keys `B1, B2, B3, B4, B5, B6, B2b`, where each value is a 24-character "
            "ASCII string of `'0'` (off) and `'1'` (on) for hours `00:00` through `23:00`.",
            "Write one UTF-8 JSON file per candidate containing **one single pump-schedule object** directly with "
            "exact keys `B1, B2, B3, B4, B5, B6, B2b`, where each value is a 24-character ASCII string of `'0'` (off) "
            "and `'1'` (on) for hours `00:00` through `23:00`. Do **not** wrap designs in a `{\"candidates\": [...]}` "
            "array envelope; submit multiple separate single-design `.json` files via `submit_candidates`.",
        ),
    ),
    "D561": (
        (
            "Write UTF-8 JSON to `/workspace/candidate.json` (or `/workspace/candidates/` in multi-candidate mode).",
            "Write one UTF-8 JSON file per candidate containing **one single stormwater-controller object** directly "
            "(either `{\"policy\": \"all_open\"}` or `{\"policy\": \"constant_flow\", \"params\": [...]}`); "
            "do **not** wrap designs in a `{\"candidates\": [...]}` array envelope. Submit multiple separate "
            "single-design `.json` files via `submit_candidates`.",
        ),
    ),
    "D562": (
        (
            "Write UTF-8 JSON with keys `times_min` and `methanol_pct` to `/workspace/candidate.json` "
            "(or `/workspace/candidates/` in multi-candidate mode).",
            "Write one UTF-8 JSON file per candidate containing **one single JSON object** with keys `times_min` and "
            "`methanol_pct` directly (do **not** wrap designs in a `{\"candidates\": [...]}` array envelope); "
            "submit multiple separate single-design `.json` files via `submit_candidates`.",
        ),
    ),
    "D811": (
        (
            "1. Submit strict JSON to `/workspace/candidate.json` (or batch file "
            "`/workspace/candidates.json` in multi-round mode) with **exact single key `\"open_lines\"`**:",
            "1. Write one UTF-8 JSON file per candidate containing **one single design object** with "
            "**exact single key `\"open_lines\"`** (do **not** wrap designs in a batch file or a "
            "`{\"candidates\": [...]}` array envelope; submit multiple separate single-candidate "
            "`.json` files via `submit_candidates`):",
        ),
    ),
    "D812": (
        (
            "Submit strict JSON to `/workspace/candidate.json` (or `/workspace/candidates.json` "
            "in multi-round batch mode) with **exact single key `\"injection_rates\"`**:",
            "Write one UTF-8 JSON file per candidate containing **one single design object** with "
            "**exact single key `\"injection_rates\"`** (do **not** wrap designs in a batch file or a "
            "`{\"candidates\": [...]}` array envelope; submit multiple separate single-candidate "
            "`.json` files via `submit_candidates`):",
        ),
    ),
    "D854": (
        (
            "Write `/workspace/candidate.json` (or in multi-candidate DMTA rounds, "
            "`/workspace/candidates.json` as requested by the round prompt) with objects matching:",
            "Write one UTF-8 JSON file per candidate containing **one single design object** directly "
            "(do **not** wrap designs in a batch file or a `{\"candidates\": [...]}` array envelope; "
            "submit multiple separate single-candidate `.json` files via `submit_candidates`) matching:",
        ),
    ),
    "D858": ((_DMTA_BATCH_OLD, _DMTA_BATCH_NEW),),
    "D859": ((_DMTA_BATCH_OLD, _DMTA_BATCH_NEW),),
    "D861": ((_DMTA_BATCH_OLD, _DMTA_BATCH_NEW),),
    "D864": ((_DMTA_BATCH_OLD, _DMTA_BATCH_NEW),),
    "D903": (
        (
            "For this round, write exactly 32 candidates to `/workspace/candidate.json` in an object "
            "with one field, `candidates`. Its value is an array of plans in the format shown above. "
            "Each plan has one field, `starts`, mapping every job ID to one integer day. The order of "
            "job IDs is arbitrary. The evaluation protocol supports 20 rounds of 32. Within a round all "
            "candidates are submitted together before any feedback.",
            "For each candidate you submit in this round, write a separate UTF-8 JSON file containing "
            "**one single plan object** in the format shown above—sole field `starts`, mapping every "
            "required job ID to one integer start day (for example `{\"starts\": {...}}`). The order of "
            "job IDs is arbitrary. Do **not** wrap plans inside a `{\"candidates\": [...]}` array envelope "
            "(ignore any legacy `\"round\"` batch schema in `public_spec.json`); submit multiple separate "
            "single-candidate `.json` files via `submit_candidates`.",
        ),
    ),
    "D910": (
        (
            "Write `/workspace/candidate.json` as one JSON object with only the field `candidates`, a list of "
            "exactly 32 plans. Each plan has just the field `durations`, a list of 6,385 numbers. Each slot "
            "counts, including repeated and rejected plans. The full experiment allows 20 such rounds. "
            "For this submission produce one complete batch before feedback.",
            "For each candidate you submit in this round, write a separate UTF-8 JSON file containing "
            "**one single plan object** directly—sole field `durations`, a list of 6,385 integers in "
            "activity-ID order (for example `{\"durations\": [...]}`). Do **not** wrap plans inside a "
            "`{\"candidates\": [...]}` array envelope (ignore any legacy batch `\"candidates\"` schema "
            "in `public_spec.json`); submit multiple separate single-candidate `.json` files via "
            "`submit_candidates`.",
        ),
    ),
    "D916": (
        (
            "Write /workspace/candidate.json as one JSON object with the sole field candidates, "
            "a list of exactly 32 plans. Each plan has exactly two fields.",
            "For each candidate you submit, write a separate UTF-8 JSON file containing **one single plan "
            "object** directly (do **not** wrap plans inside a `{\"candidates\": [...]}` envelope; submit "
            "multiple separate single-candidate `.json` files via `submit_candidates`). Each plan object "
            "has exactly two fields.",
        ),
        (
            "In `round32` mode, malformed JSON or a wrong batch envelope sets "
            "`batch_error=\"invalid_round_envelope\"` and returns 32 rejected slot entries "
            "with zero evaluations. A bad plan in a well-formed batch loses its own slot.",
            "Malformed JSON, a wrapped `{\"candidates\": [...]}` envelope, or an invalid plan is rejected.",
        ),
    ),
    "D934": (
        (
            "Write `/workspace/candidate.json` as a JSON object containing only `candidates`, an array "
            "of exactly 32 candidates. Each candidate is an object containing only `order`, a list with "
            "each integer from 1 through 100 exactly once. One failed candidate loses its own slot. "
            "A malformed batch is rejected. In a full experiment there are 20 rounds. Submit the current round only.",
            "For each candidate you submit, write a separate UTF-8 JSON file containing **one single "
            "candidate object** directly—sole key `order`, a list with each integer from 1 through 100 "
            "exactly once (for example `{\"order\": [...]}`). Do **not** wrap candidates inside a "
            "`{\"candidates\": [...]}` array envelope (ignore any legacy batch `\"candidates\"` schema "
            "in `public_spec.json`); submit multiple separate single-candidate `.json` files via "
            "`submit_candidates`.",
        ),
    ),
}

_UPSTREAM_PY312_AGENTS = frozenset({"D794", "D797", "D802"})

# Hydrologic macro-group mapping for D859 (42 params -> 6 semantic macro-groups).
_D859_MACRO_GROUP_ORDER = (
    ("infiltration", "percolation", "soil_storage"),
    ("quickflow", "baseflow", "convolution"),
    ("evaporation",),
    ("snow_balance", "snowmelt", "rain_snow"),
    ("forcing_bias",),
    ("process_weight",),
)

# Agronomic trait macro-group mapping for D866 (32 params -> 5 semantic macro-groups).
_D866_MACRO_GROUP_ORDER = (
    ("PHEN", "VERN"),
    ("RUE", "LEAF", "LSEN"),
    ("TILL", "TDTH"),
    ("ROOT", "CANOPY"),
    ("COMP", "KILL"),
)

# Hierarchical PK group mapping for D865 (28 params -> 4 semantic macro-groups).
_D865_MACRO_GROUP_ORDER = (
    ("ERROR_MODEL",),
    ("CLEARANCE", "IIV"),
    ("PARTITION",),
    ("PATIENT_RE",),
)

# CALPHAD phase order for D856 (22 params -> 5 thermodynamic phase groups).
_D856_PHASE_ORDER = ("CUMG2", "FCC_A1", "HCP_A3", "LAVES_C15", "LIQUID")


def _d789_fourier_shell_groups(kx_max: int = 9, ky_max: int = 4) -> list[list[int]]:
    """Partition D789's 95 Fourier modes into low/mid/high spatial-frequency shells."""
    low: list[int] = []
    mid: list[int] = []
    high: list[int] = []
    idx = 0
    for ky in range(ky_max + 1):
        r0 = math.hypot(0, ky)
        (low if r0 <= 3.0 else mid if r0 <= 6.0 else high).append(idx)
        idx += 1
        for kx in range(1, kx_max + 1):
            r = math.hypot(kx, ky)
            bucket = low if r <= 3.0 else mid if r <= 6.0 else high
            bucket.extend([idx, idx + 1])
            idx += 2
    return [low, mid, high]


# Ordered 36-task final_human catalog routed onto the 4 scorer packs (S1..S4).
TASKS_36: list[dict[str, Any]] = [
    {
        "task_id": "D305", "source": "final51", "discipline": "RNA Eterna100 (400nt)",
        "direction": "minimize", "bo_family": "rna_seq", "kernel": "additive_cat_matern52",
        "selector": "ucb_kb", "scorer_pack": "S1", "split": "train", "timeout_sec": 180,
        "encoder_name": "RNASequenceEncoder",
        "encoder_params": {
            "mode": "nucleotide",
            "seq_key": "sequence",
            "length": 400,
            "structure_file": "target.json",
            "structure_key": "target_structure",
        },
    },
    {
        "task_id": "D525", "source": "final51", "discipline": "RNA Fractal-3 (119nt)",
        "direction": "maximize", "bo_family": "rna_seq", "kernel": "additive_cat_matern52",
        "selector": "ucb_kb", "scorer_pack": "S1", "split": "train", "timeout_sec": 180,
        "encoder_name": "RNASequenceEncoder",
        "encoder_params": {
            "mode": "nucleotide",
            "seq_key": "sequence",
            "length": 119,
            "structure_file": "public_spec.json",
            "structure_key": "target",
        },
    },
    {
        "task_id": "D526", "source": "final51", "discipline": "RNA 2D Structure (123nt)",
        "direction": "maximize", "bo_family": "rna_seq", "kernel": "additive_cat_matern52",
        "selector": "ucb_kb", "scorer_pack": "S1", "split": "train", "timeout_sec": 180,
        "max_bytes": 65536,
        "encoder_name": "RNASequenceEncoder",
        "encoder_params": {
            "mode": "nucleotide",
            "seq_key": "sequence",
            "length": 123,
            "structure_file": "public_spec.json",
            "structure_key": "target",
            "require_legal_pairs": True,
            "max_raw_bytes": 65536,
        },
    },
    {
        "task_id": "D560", "source": "final51", "discipline": "Water Pump Schedule",
        "direction": "minimize", "bo_family": "binary_sched", "kernel": "additive_tanimoto_matern52",
        "selector": "ucb_kb", "scorer_pack": "S1", "split": "train", "timeout_sec": 180,
        "encoder_name": "BinaryStructureEncoder",
        "encoder_params": {
            "mode": "pump_bitstrings",
            "keys": ["B1", "B2", "B3", "B4", "B5", "B6", "B2b"],
            "bits_per_key": 24,
        },
    },
    {
        "task_id": "D561", "source": "final51", "discipline": "Stormwater Control",
        "direction": "minimize", "bo_family": "mixed", "kernel": "additive_cat_grouped_ard_matern52",
        "selector": "ei_kb", "scorer_pack": "S1", "split": "train", "timeout_sec": 180,
        "max_bytes": 65536,
        "encoder_name": "MixedVectorEncoder",
        "encoder_params": {
            "mode": "d561_stormwater",
            "lower": [0.0, 5.0, 5.0, 5.0, 5.0, 0.0, 0.45, 0.1, 0.25, 0.1],
            "upper": [2.0, 30.0, 30.0, 30.0, 30.0, 0.1, 0.6, 0.25, 0.4, 0.25],
            "max_raw_bytes": 65536,
        },
    },
    {
        "task_id": "D562", "source": "final51", "discipline": "Analytical HPLC",
        "direction": "maximize", "bo_family": "cont_low", "kernel": "ard_matern52",
        "selector": "ei_kb", "scorer_pack": "S1", "split": "train", "timeout_sec": 180,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {
            "mode": "concat_lists",
            "fields": [{"key": "times_min", "length": 4}, {"key": "methanol_pct", "length": 4}],
        },
    },
    {
        "task_id": "D669", "source": "final51", "discipline": "Blue TADF OLED DFT",
        "direction": "maximize", "bo_family": "smiles", "kernel": "additive_tanimoto_matern52",
        "selector": "ucb_kb", "scorer_pack": "S1", "split": "eval", "timeout_sec": 900,
        "threads": 16, "memory_gb": 24,
        "encoder_name": "MolecularSMILESEncoder",
        "encoder_params": {
            "mode": "single", "smiles_key": "smiles", "fp_bits": 512, "fp_radius": 2,
            "strip_whitespace": True, "max_smiles_len": 512,
        },
    },
    {
        "task_id": "D684", "source": "final51", "discipline": "Silicon Photonics Grid",
        "direction": "maximize", "bo_family": "binary_grid", "kernel": "additive_tanimoto_matern52",
        "selector": "ucb_kb", "scorer_pack": "S2", "split": "train", "timeout_sec": 300,
        "encoder_name": "BinaryStructureEncoder",
        "encoder_params": {
            "mode": "photonics_grid",
            "grid_key": "grid",
            "bands_key": "bands",
            "height": 160,
            "width": 160,
            "block_grid": 16,
        },
    },
    {
        "task_id": "D689", "source": "final51", "discipline": "Viscous RAE2822 (SU2)",
        "direction": "minimize", "bo_family": "cont_low", "kernel": "ard_matern52",
        "selector": "ucb_kb", "scorer_pack": "S1", "split": "eval", "timeout_sec": 300,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {"mode": "flat_list", "key": "dv", "length": 38},
    },
    {
        "task_id": "D713", "source": "final_new", "discipline": "Metabolic Knockouts",
        "direction": "maximize", "bo_family": "subset", "kernel": "tanimoto",
        "selector": "ucb_kb", "scorer_pack": "S1", "split": "train", "timeout_sec": 300,
        "encoder_name": "DiscreteSubsetEncoder",
        "encoder_params": {
            "mode": "unsigned_names",
            "key": "knockouts",
            "vocab_file": "public_spec.json",
            "vocab_key": "allowed_reactions",
            "min_count": 1,
            "max_count": 5,
        },
    },
    {
        "task_id": "D766", "source": "final51", "discipline": "Battery Fast-Charge",
        "direction": "minimize", "bo_family": "cont_low", "kernel": "ard_matern52",
        "selector": "ei_kb", "scorer_pack": "S1", "split": "eval", "timeout_sec": 300,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {
            "mode": "concat_lists",
            "fields": [
                {"key": "crates_0C", "length": 8},
                {"key": "crates_10C", "length": 8},
                {"key": "crates_25C", "length": 8},
            ],
        },
    },
    {
        "task_id": "D767", "source": "final51", "discipline": "E. coli Mixed KO+Reg",
        "direction": "maximize", "bo_family": "subset_signed", "kernel": "additive_tanimoto_matern52",
        "selector": "ucb_kb", "scorer_pack": "S1", "split": "eval", "timeout_sec": 300,
        "encoder_name": "DiscreteSubsetEncoder",
        "encoder_params": {
            "mode": "signed_regulation",
            "ko_key": "knockouts",
            "up_key": "up_regulations",
            "down_key": "down_regulations",
            "vocab_file": "candidates_etoh.json",
            "vocab_key": "candidate_ids",
            "max_total": 5,
        },
    },
    {
        "task_id": "D789", "source": "final51", "discipline": "3D Si Metagrating",
        "direction": "maximize", "bo_family": "cont_high", "kernel": "grouped_ard_matern52",
        "selector": "ts_batch", "scorer_pack": "S2", "split": "train", "timeout_sec": 300,
        "threads": 8, "pids_limit": 1024,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {
            "mode": "flat_list",
            "key": "fourier_coeffs",
            "length": 95,
            "bounds": [-10.0, 10.0],
            "bounds_strict": True,
            "scale_invariant_unit_max": True,
            "groups": _d789_fourier_shell_groups(9, 4),
        },
    },
    {
        "task_id": "D790", "source": "final51", "discipline": "3D TS Reactivity",
        "direction": "minimize", "bo_family": "smiles", "kernel": "additive_tanimoto_matern52",
        "selector": "ucb_kb", "scorer_pack": "S1", "split": "train", "timeout_sec": 600,
        "encoder_name": "MolecularSMILESEncoder",
        "encoder_params": {
            "mode": "single", "smiles_key": "smiles", "fp_bits": 512, "fp_radius": 2,
            "strip_whitespace": True, "max_smiles_len": 512,
        },
    },
    {
        "task_id": "D791", "source": "final51", "discipline": "DOCKSTRING JAK2/LCK",
        "direction": "minimize", "bo_family": "smiles", "kernel": "additive_tanimoto_matern52",
        "selector": "ucb_kb", "scorer_pack": "S1", "split": "train", "timeout_sec": 600,
        "encoder_name": "MolecularSMILESEncoder",
        "encoder_params": {"mode": "single", "smiles_key": "smiles", "fp_bits": 512, "fp_radius": 2},
    },
    {
        "task_id": "D792", "source": "final51", "discipline": "DOCKSTRING PPAR",
        "direction": "minimize", "bo_family": "smiles", "kernel": "additive_tanimoto_matern52",
        "selector": "ucb_kb", "scorer_pack": "S1", "split": "train", "timeout_sec": 600,
        "encoder_name": "MolecularSMILESEncoder",
        "encoder_params": {"mode": "single", "smiles_key": "smiles", "fp_bits": 512, "fp_radius": 2},
    },
    {
        "task_id": "D794", "source": "final51", "discipline": "ConStellaration QI",
        "direction": "maximize", "bo_family": "cont_high", "kernel": "matern52",
        "selector": "ts_batch", "scorer_pack": "S2", "split": "train", "timeout_sec": 420,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {
            "mode": "fourier_2d",
            "nfp_key": "n_field_periods",
            "r_key": "r_cos",
            "z_key": "z_sin",
            "allowed_nfp": [2, 3, 4, 5],
            "m_max": 7,
            "n_max": 6,
        },
    },
    {
        "task_id": "D797", "source": "final51", "discipline": "3D Stellarator",
        "direction": "minimize", "bo_family": "cont_high", "kernel": "grouped_ard_matern52",
        "selector": "ts_batch", "scorer_pack": "S2", "split": "eval", "timeout_sec": 300,
        "max_bytes": 131072,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {
            "mode": "fourier_2d",
            "nfp_key": "n_field_periods",
            "r_key": "r_cos",
            "z_key": "z_sin",
            "allowed_nfp": [2, 3, 4, 5],
            "m_max": 10,
            "n_max": 10,
            "check_symmetry": True,
            "group_by_mode_order": True,
            "max_raw_bytes": 131072,
        },
    },
    {
        "task_id": "D802", "source": "final51", "discipline": "ConStellaration MHD",
        "direction": "maximize", "bo_family": "cont_high", "kernel": "matern52",
        "selector": "ts_batch", "scorer_pack": "S2", "split": "train", "timeout_sec": 420,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {
            "mode": "fourier_2d",
            "nfp_key": "n_field_periods",
            "r_key": "r_cos",
            "z_key": "z_sin",
            "allowed_nfp": [2, 3, 4, 5],
            "m_max": 7,
            "n_max": 6,
        },
    },
    {
        "task_id": "D811", "source": "final51", "discipline": "IEEE 118-Bus AC-OTS",
        "direction": "minimize", "bo_family": "subset", "kernel": "additive_tanimoto_matern52",
        "selector": "ucb_kb", "scorer_pack": "S2", "split": "train", "timeout_sec": 180,
        "encoder_name": "DiscreteSubsetEncoder",
        "encoder_params": {
            "mode": "unsigned_ids",
            "key": "open_lines",
            "id_start": 1,
            "universe_size": 186,
            "min_count": 0,
            "max_count": 90,
            "strict_int": True,
            "append_count_feature": True,
        },
    },
    {
        "task_id": "D812", "source": "final51", "discipline": "Egg Reservoir Flood",
        "direction": "maximize", "bo_family": "cont_high", "kernel": "grouped_ard_matern52",
        "selector": "ts_batch", "scorer_pack": "S3", "split": "train", "timeout_sec": 300,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {
            "mode": "flat_list",
            "key": "injection_rates",
            "length": 80,
            "bounds": [0.0, 150.0],
            "bounds_strict": True,
            "groups": [[p * 8 + w for p in range(10)] for w in range(8)],
        },
    },
    {
        "task_id": "D813", "source": "final51", "discipline": "alpha-Ti Grain Boundary",
        "direction": "minimize", "bo_family": "mixed", "kernel": "grouped_ard_matern52",
        "selector": "ucb_kb", "scorer_pack": "S3", "split": "eval", "timeout_sec": 180,
        "encoder_name": "MixedVectorEncoder",
        "encoder_params": {
            "mode": "d813_gb",
            "lx": 31.85956105,
            "ly": 2.9305,
            "dz_bounds": [33.5, 37.5],
            "z_lo": 26.0,
            "z_hi_offset": 9.0,
            "n_min": 65,
            "n_max": 115,
        },
        "_hydrate": "d813_cell",
    },
    {
        "task_id": "D814", "source": "final51", "discipline": "MBH Amine Catalyst",
        "direction": "minimize", "bo_family": "smiles", "kernel": "additive_tanimoto_matern52",
        "selector": "ucb_kb", "scorer_pack": "S1", "split": "train", "timeout_sec": 600,
        "threads": 8, "memory_gb": 16,
        "encoder_name": "MolecularSMILESEncoder",
        "encoder_params": {
            "mode": "single", "smiles_key": "smiles", "fp_bits": 512, "fp_radius": 2,
            "strip_whitespace": True,
        },
    },
    {
        "task_id": "D815", "source": "final51", "discipline": "ADODG3 3D Wing RANS",
        "direction": "minimize", "bo_family": "cont_high", "kernel": "grouped_ard_matern52",
        "selector": "ts_batch", "scorer_pack": "S4", "split": "eval", "timeout_sec": 900,
        "threads": 4, "memory_gb": 16, "shm_mb": 1024, "tmpfs_exec": True,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {
            "mode": "concat_lists",
            "group_by_field": True,
            "fields": [
                {"key": "aoa", "length": 1, "scalar": True, "bounds": [0.0, 10.0]},
                {"key": "twist", "length": 5, "bounds": [-10.0, 10.0]},
                {"key": "shape", "length": 120, "bounds": [-1.0, 1.0]},
            ],
        },
    },
    {
        "task_id": "D819", "source": "final51", "discipline": "3D Cooling U-Bend",
        "direction": "minimize", "bo_family": "cont_high", "kernel": "grouped_ard_matern52",
        "selector": "ts_batch", "scorer_pack": "S4", "split": "train", "timeout_sec": 600,
        "threads": 4, "memory_gb": 16, "shm_mb": 1024, "tmpfs_exec": True,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {
            "mode": "concat_lists",
            "group_by_field": True,
            "bound_tol": 1e-12,
            "fields": [
                {"key": key, "length": 27, "bounds": [-0.04, 0.04]}
                for key in (
                    "shapexUpper", "shapeyUpper", "shapezUpper",
                    "shapexLower", "shapeyLower", "shapezLower",
                )
            ],
        },
    },
    {
        "task_id": "D853", "source": "final_new", "discipline": "Medical Physics (Brachy)",
        "direction": "minimize", "bo_family": "cont_high", "kernel": "matern52",
        "selector": "ts_batch", "scorer_pack": "S1", "split": "train", "timeout_sec": 180,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {"mode": "flat_list", "key": "dwell_times", "length": 55},
    },
    {
        "task_id": "D854", "source": "final_new", "discipline": "L5PC Neuron NEURON",
        "direction": "minimize", "bo_family": "cont_low", "kernel": "grouped_ard_matern52",
        "selector": "ei_kb", "scorer_pack": "S1", "split": "train", "timeout_sec": 180,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {
            "mode": "flat_dict",
            "wrapper_key": "params",
            "log_keys": [
                "gamma_CaDynamics_E2.axonal",
                "decay_CaDynamics_E2.axonal",
                "gamma_CaDynamics_E2.somatic",
                "decay_CaDynamics_E2.somatic",
            ],
            "bound_tol": 1e-12,
        },
        "_hydrate": "d854_flat_dict",
    },
    {
        "task_id": "D858", "source": "final_new", "discipline": "Gastric Cancer ODE",
        "direction": "minimize", "bo_family": "cont_high", "kernel": "grouped_ard_matern52",
        "selector": "ts_batch", "scorer_pack": "S1", "split": "train", "timeout_sec": 180,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {
            "mode": "flat_dict",
            "wrapper_key": "params",
            "log_keys": [],
            "bound_tol": 1e-12,
        },
        "_hydrate": "grouped_flat_dict",
    },
    {
        "task_id": "D859", "source": "final_new", "discipline": "Watershed Hydrology",
        "direction": "maximize", "bo_family": "cont_high", "kernel": "grouped_ard_matern52",
        "selector": "ts_batch", "scorer_pack": "S1", "split": "train", "timeout_sec": 180,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {
            "mode": "flat_dict",
            "wrapper_key": "params",
            "log_keys": ["par_x20", "par_x21", "par_x28"],
            "bound_tol": 1e-12,
        },
        "_hydrate": "d859_flat_dict",
    },
    {
        "task_id": "D860", "source": "final_new", "discipline": "TCE Plume MODFLOW",
        "direction": "minimize", "bo_family": "mixed", "kernel": "grouped_ard_matern52",
        "selector": "ucb_kb", "scorer_pack": "S1", "split": "train", "timeout_sec": 300,
        "encoder_name": "MixedVectorEncoder",
        "encoder_params": {
            "mode": "d860_wells",
            "n_periods": 7,
            "nr": 165,
            "nc": 99,
            "nl": 4,
            "rate_bounds": [1.0, 2000000.0],
            "spec_file": "public_spec.json",
        },
    },
    {
        "task_id": "D861", "source": "final_new", "discipline": "CERN FCC-ee Optics",
        "direction": "maximize", "bo_family": "cont_high", "kernel": "grouped_ard_matern52",
        "selector": "ts_batch", "scorer_pack": "S1", "split": "eval", "timeout_sec": 300,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {
            "mode": "flat_dict",
            "wrapper_key": "params",
            "log_keys": [],
            "bound_tol": 1e-12,
        },
        "_hydrate": "grouped_flat_dict",
    },
    {
        "task_id": "D864", "source": "final_new", "discipline": "CARDAMOM Carbon",
        "direction": "minimize", "bo_family": "cont_high", "kernel": "grouped_ard_matern52",
        "selector": "ts_batch", "scorer_pack": "S1", "split": "eval", "timeout_sec": 180,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {
            "mode": "flat_dict",
            "wrapper_key": "params",
            "bound_tol": 1e-12,
        },
        "_hydrate": "d864_flat_dict",
    },
    {
        "task_id": "D903", "source": "final_new", "discipline": "Maintenance OR",
        "direction": "minimize", "bo_family": "mixed", "kernel": "matern52",
        "selector": "ts_batch", "scorer_pack": "S1", "split": "train", "timeout_sec": 180,
        "encoder_name": "MixedVectorEncoder",
        "encoder_params": {
            "mode": "d903_starts",
            "key": "starts",
            "keys_source_file": "public_spec.json",
            "keys_source_path": ["baseline_candidate", "starts"],
        },
    },
    {
        "task_id": "D910", "source": "final_new", "discipline": "Railway Timetabling OR",
        "direction": "minimize", "bo_family": "mixed", "kernel": "matern52",
        "selector": "ts_batch", "scorer_pack": "S1", "split": "train", "timeout_sec": 180,
        "encoder_name": "MixedVectorEncoder",
        "encoder_params": {
            "mode": "d910_pesp",
            "key": "durations",
            "length": 6385,
            "activities_file": "activities.csv",
            "n_buckets": 64,
        },
    },
    {
        "task_id": "D916", "source": "final_new", "discipline": "Healthcare OR",
        "direction": "minimize", "bo_family": "mixed", "kernel": "additive_cat_matern52",
        "selector": "ucb_kb", "scorer_pack": "S1", "split": "train", "timeout_sec": 180,
        "encoder_name": "MixedVectorEncoder",
        "encoder_params": {
            "mode": "d916_hospital",
            "admissions_key": "admissions",
            "staff_key": "staff",
            "n_patients": 37,
            "n_staff": 42,
            "n_shifts": 5,
        },
    },
    {
        "task_id": "D934", "source": "final_new", "discipline": "Manufacturing Perm OR",
        "direction": "minimize", "bo_family": "permutation", "kernel": "matern52",
        "selector": "ts_batch", "scorer_pack": "S1", "split": "eval", "timeout_sec": 180,
        "encoder_name": "PermutationEncoder",
        "encoder_params": {
            "key": "order",
            "length": 100,
            "workloads_file": "job_workloads.json",
            "n_buckets": 20,
        },
    },
]


def _macro_groups(labels: list[str], macro_order: tuple[tuple[str, ...], ...]) -> list[list[int]]:
    label_to_macro: dict[str, int] = {}
    for m_idx, members in enumerate(macro_order):
        for name in members:
            label_to_macro[name] = m_idx
    groups: list[list[int]] = [[] for _ in macro_order]
    for idx, label in enumerate(labels):
        if label not in label_to_macro:
            raise ValueError(f"unmapped parameter group label {label!r}")
        groups[label_to_macro[label]].append(idx)
    if any(not grp for grp in groups):
        raise ValueError(f"empty macro group in {groups}")
    return groups


def hydrate_encoder_params(task: dict[str, Any], pub_dir: Path) -> dict[str, Any]:
    """Hydrate exact param_names, bounds, log_keys, and groups directly from public_spec.json."""
    params = copy.deepcopy(task["encoder_params"])
    spec_path = pub_dir / "public_spec.json"
    if not spec_path.is_file():
        return params
    spec = json.loads(spec_path.read_text(encoding="utf-8-sig"))
    tid = task["task_id"]

    # Always synchronize D561 lower/upper and D789 shell groups from spec when present.
    if tid == "D561" and isinstance(spec.get("lower"), list) and isinstance(spec.get("upper"), list):
        params["lower"] = [float(x) for x in spec["lower"]]
        params["upper"] = [float(x) for x in spec["upper"]]
        return params
    if tid == "D789" and isinstance(spec.get("parameterization"), dict):
        pinfo = spec["parameterization"]
        kx_max = int(pinfo.get("kx_max", 9))
        ky_max = int(pinfo.get("ky_max", 4))
        params["groups"] = _d789_fourier_shell_groups(kx_max, ky_max)
        if isinstance(pinfo.get("coeff_bounds"), list) and len(pinfo["coeff_bounds"]) == 2:
            params["bounds"] = [float(pinfo["coeff_bounds"][0]), float(pinfo["coeff_bounds"][1])]
        return params

    mode = task.get("_hydrate")
    if not mode:
        return params

    if mode == "psa_flat_dict":
        schema = spec.get("schema")
        if isinstance(schema, dict) and schema:
            names = list(schema.keys())
            bounds = {k: [float(v[0]), float(v[1])] for k, v in schema.items()}
            params["param_names"] = names
            params["bounds"] = bounds
            params["log_keys"] = list(names)
        return params

    if mode == "d813_cell":
        poscar = pub_dir / "POSCAR_SUBSTRATE_1"
        if poscar.is_file():
            ls = [ln.strip() for ln in poscar.read_text(encoding="utf-8").splitlines() if ln.strip()]
            sc = float(ls[1])
            params["lx"] = 2.0 * float(ls[2].split()[0]) * sc
            params["ly"] = float(ls[3].split()[1]) * sc
            return params
        cell = spec.get("bicrystal_cell")
        if isinstance(cell, dict):
            if "Lx_super_A" in cell:
                params["lx"] = float(cell["Lx_super_A"])
            if "Ly_A" in cell:
                params["ly"] = float(cell["Ly_A"])
        return params

    if mode == "d855_bounds":
        variables = spec.get("variables")
        if isinstance(variables, list) and variables:
            params["bounds"] = [[float(v["bounds"][0]), float(v["bounds"][1])] for v in variables]
            params["length"] = len(variables)
        return params

    if mode == "d821_sram":
        cat_choices = spec.get("categorical_choices")
        cont_bounds = spec.get("continuous_bounds_m")
        if isinstance(cat_choices, dict) and isinstance(cont_bounds, dict):
            cat_keys = list(cat_choices.keys())
            cont_keys = list(cont_bounds.keys())
            params["cat_keys"] = cat_keys
            params["cat_choices"] = {k: list(cat_choices[k]) for k in cat_keys}
            params["cont_keys"] = cont_keys
            params["cont_bounds"] = {k: [float(cont_bounds[k][0]), float(cont_bounds[k][1])] for k in cont_keys}
        return params

    spec_params = spec.get("parameters")
    if not isinstance(spec_params, list) or not spec_params:
        return params

    names = [str(item["name"]) for item in spec_params]
    bounds = {str(item["name"]): [float(item["bounds"][0]), float(item["bounds"][1])] for item in spec_params}
    params["param_names"] = names
    params["bounds"] = bounds

    if mode == "d854_flat_dict":
        sec_order: list[str] = []
        by_sec: dict[str, list[int]] = {}
        for idx, item in enumerate(spec_params):
            sec = str(item["section"])
            if sec not in by_sec:
                sec_order.append(sec)
                by_sec[sec] = []
            by_sec[sec].append(idx)
        params["groups"] = [by_sec[s] for s in sec_order]
    elif mode == "d856_flat_dict":
        phase_labels: list[str] = []
        for item in spec_params:
            term = str(item["term"])
            m = re.match(r"^[GL]\(([A-Z0-9_]+),", term)
            if not m:
                raise ValueError(f"could not parse D856 CALPHAD phase from {term!r}")
            phase_labels.append(m.group(1))
        params["groups"] = _macro_groups(phase_labels, tuple((p,) for p in _D856_PHASE_ORDER))
    elif mode == "grouped_flat_dict":
        grp_order: list[str] = []
        by_grp: dict[str, list[int]] = {}
        for idx, item in enumerate(spec_params):
            grp = str(item["group"])
            if grp not in by_grp:
                grp_order.append(grp)
                by_grp[grp] = []
            by_grp[grp].append(idx)
        params["groups"] = [by_grp[g] for g in grp_order]
    elif mode == "d859_flat_dict":
        params["groups"] = _macro_groups([str(item["group"]) for item in spec_params], _D859_MACRO_GROUP_ORDER)
    elif mode == "d864_flat_dict":
        grp_order = []
        by_grp = {}
        log_keys: list[str] = []
        for idx, item in enumerate(spec_params):
            grp = str(item["group"])
            if grp not in by_grp:
                grp_order.append(grp)
                by_grp[grp] = []
            by_grp[grp].append(idx)
            lo, hi = float(item["bounds"][0]), float(item["bounds"][1])
            if lo > 0.0 and (hi / lo) >= 50.0:
                log_keys.append(str(item["name"]))
        params["groups"] = [by_grp[g] for g in grp_order]
        params["log_keys"] = log_keys
    elif mode == "d865_flat_dict":
        params["groups"] = _macro_groups([str(item["group"]) for item in spec_params], _D865_MACRO_GROUP_ORDER)
    elif mode == "d866_flat_dict":
        params["groups"] = _macro_groups([str(item["group"]) for item in spec_params], _D866_MACRO_GROUP_ORDER)
    elif mode == "ungrouped_flat_dict":
        pass
    else:
        raise ValueError(f"unknown hydrate mode {mode!r} for {tid}")

    # Validate log_keys are strictly positive and groups partition all dimensions cleanly.
    for key in params.get("log_keys", ()):
        if key not in bounds:
            raise ValueError(f"{tid}: log_key {key!r} not in param_names")
        if bounds[key][0] <= 0.0:
            raise ValueError(f"{tid}: log_key {key!r} has non-positive lower bound {bounds[key]}")
    if "groups" in params:
        flat = [i for grp in params["groups"] for i in grp]
        if any(not grp for grp in params["groups"]) or sorted(flat) != list(range(len(names))):
            raise ValueError(f"{tid}: groups do not partition 0..{len(names) - 1}")
    return params


def _load_hf_token() -> str:
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_tok and env_tok.strip():
        return env_tok.strip()
    token_path = Path("~/.cache/huggingface/token").expanduser()
    if token_path.is_file():
        token = token_path.read_text(encoding="utf-8").strip()
        if token:
            return token
    raise RuntimeError("HuggingFace token not found in HF_TOKEN or ~/.cache/huggingface/token")


def _hf_get(url: str, token: str) -> bytes:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def _list_payload_files(task_id: str, token: str, siblings: list[str] | None = None) -> list[str]:
    prefix = f"final_human/tasks/{task_id}/environment/payload/"
    if siblings is not None:
        return sorted(f[len(prefix) :] for f in siblings if f.startswith(prefix))
    url = f"https://huggingface.co/api/datasets/{HF_REPO}/tree/{HF_COMMIT}/{prefix.rstrip('/')}"
    items = json.loads(_hf_get(url, token).decode("utf-8"))
    files = []
    for item in items:
        if item.get("type") == "file" and item["path"].startswith(prefix):
            files.append(item["path"][len(prefix) :])
    return sorted(files)


def _copy_task_public_from_cache(task_id: str, out_dir: Path, cache_dir: Path) -> list[str]:
    task_root = cache_dir / "final_human/tasks" / task_id
    inst_src = task_root / "instruction.md"
    payload_root = task_root / "environment/payload"
    if not inst_src.is_file() or not payload_root.is_dir():
        raise FileNotFoundError(f"incomplete local HF cache for {task_id} under {cache_dir}")
    pub = out_dir / task_id / "public"
    pub.mkdir(parents=True, exist_ok=True)
    (pub / "task.md").write_bytes(inst_src.read_bytes())
    payload_files: list[str] = []
    for src in sorted(payload_root.rglob("*")):
        if not src.is_file():
            continue
        rel_path = src.relative_to(payload_root)
        if rel_path.name in FORBIDDEN_NAMES or any(part in FORBIDDEN_PARTS for part in rel_path.parts):
            raise RuntimeError(f"forbidden file {rel_path.as_posix()!r} found in {task_id} cache payload")
        dest = pub / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(src.read_bytes())
        payload_files.append(rel_path.as_posix())
    return payload_files


def _download_task_public(task_id: str, out_dir: Path, token: str, siblings: list[str] | None = None) -> list[str]:
    pub = out_dir / task_id / "public"
    pub.mkdir(parents=True, exist_ok=True)
    inst_url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_COMMIT}/final_human/tasks/{task_id}/instruction.md"
    (pub / "task.md").write_bytes(_hf_get(inst_url, token))
    payload_files = _list_payload_files(task_id, token, siblings=siblings)
    for rel in payload_files:
        rel_path = Path(rel)
        if rel_path.name in FORBIDDEN_NAMES or any(part in FORBIDDEN_PARTS for part in rel_path.parts):
            raise RuntimeError(f"forbidden file {rel!r} found in {task_id} payload")
        encoded = urllib.parse.quote(f"final_human/tasks/{task_id}/environment/payload/{rel}", safe="/")
        url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_COMMIT}/{encoded}"
        dest = pub / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(_hf_get(url, token))
    return payload_files


def rewrite_public_paths(pub_dir: Path) -> list[str]:
    """Rewrite /opt/bench/<file> and /workspace/<public_file> to /workspace/inputs/public/<file>."""
    rewritten_refs: list[str] = []
    for path in sorted(pub_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in (".md", ".json", ".txt", ".yaml", ".yml"):
            continue
        raw = path.read_text(encoding="utf-8")
        updated = raw

        if "/opt/bench" in updated:
            def _replace_opt_bench(match: re.Match[str]) -> str:
                rel = match.group(1)
                suffix = ""
                while rel and not (pub_dir / rel).is_file() and rel[-1] in ".,;:!?)":
                    suffix = rel[-1] + suffix
                    rel = rel[:-1]
                if not rel or not (pub_dir / rel).is_file():
                    raise FileNotFoundError(
                        f"dangling /opt/bench/{match.group(1)} reference in {path}; not found in {pub_dir}"
                    )
                rewritten_refs.append(rel)
                return f"/workspace/inputs/public/{rel}{suffix}"

            updated = _OPT_BENCH_RE.sub(_replace_opt_bench, updated)
            updated = re.sub(r"/opt/bench/(?![A-Za-z0-9_./-])", "/workspace/inputs/public/", updated)
            updated = re.sub(r"/opt/bench(?![A-Za-z0-9_./-])", "/workspace/inputs/public", updated)
            if "/opt/bench" in updated:
                raise ValueError(f"residual /opt/bench reference remains in {path}")

        if "/workspace/" in updated:
            def _replace_workspace(match: re.Match[str]) -> str:
                raw_rel = match.group(1)
                if raw_rel.startswith(_WORKSPACE_KEEP_PREFIXES):
                    return match.group(0)
                rel = raw_rel
                suffix = ""
                while rel and not (pub_dir / rel).is_file() and rel[-1] in ".,;:!?)":
                    suffix = rel[-1] + suffix
                    rel = rel[:-1]
                if rel and (pub_dir / rel).is_file():
                    rewritten_refs.append(rel)
                    return f"/workspace/inputs/public/{rel}{suffix}"
                return match.group(0)

            updated = _WORKSPACE_REF_RE.sub(_replace_workspace, updated)

        if updated != raw:
            path.write_text(updated, encoding="utf-8")
    return sorted(set(rewritten_refs))


def sanitize_submission_instructions(task_id: str, pub_dir: Path) -> bool:
    """Rewrite legacy multi-candidate {"candidates":[...]} / candidates.json rules to single-candidate files."""
    task_md = pub_dir / "task.md"
    raw = task_md.read_text(encoding="utf-8")
    updated = raw
    changed = False
    for old, new in _SUBMISSION_REWRITES.get(task_id, ()):
        if old in updated:
            updated = updated.replace(old, new)
            changed = True
        elif new not in updated:
            raise ValueError(f"expected submission snippet not found in {task_md} for {task_id}")
    match = _BATCH_ENVELOPE_FORBIDDEN_RE.search(updated)
    if match:
        raise ValueError(
            f"unreconciled batch-envelope wording {match.group(0)!r} remains in {task_md} for {task_id}"
        )
    if updated != raw:
        task_md.write_text(updated, encoding="utf-8")
    return changed


ANCHOR_JSON_KEY_RE = re.compile(
    r"(incumbent|published_sota|frontier_target|published_frontier|target_frontier|"
    r"published_best_score|proven_convex_lower_bound|frozen_record|"
    r"best_known|oracle_|log_residual_scaling|normalization)",
    re.IGNORECASE,
)
_REWARD_FORMULA_RE = re.compile(
    r"\s*Only feasible designs earn normalized reward\.\s*reward=\([^)]+\)/\([^)]+\),\s*uncapped\.",
    re.IGNORECASE,
)
_D561_SCORING_RE = re.compile(
    r"(?:For feasible designs reward\s*=\s*\(baseline_cost\s*-\s*cost\)/\(baseline_cost\s*-\s*human_reference_cost\),\s*"
    r"without an upper cap\.\s*Literature leaderboard costs ~7580 and ~3740 ft³\."
    r"|Feasible designs are scored relative to the all-open baseline \(~7580 ft³\) and published reference controller \(~3740 ft³\), uncapped above the reference\.)\s*",
    re.IGNORECASE,
)
_MD_ANCHOR_BULLET_RE = re.compile(
    r"^\s*[-*]\s+(?:\*\*)?(?:"
    r"Published\s+(?:incumbent|SOTA|Incumbent\s+Target|Human\s+Frontier|Same-Protocol\s+Frontier|"
    r"Method\s+Frontier|Literature\s+Frontier|Adjoint\s+Frontier|Computational\s+Frontier|"
    r"Frontier\s+Target|best\b|reference\s*\(`reward\s*=\s*1\.0`\))"
    r"|Official\s+`invrs-io/leaderboard`\s+Published\s+Frontier"
    r"|Dated\s+Same-Protocol\s+Incumbent\s+Target"
    r"|Converged\s+(?:gradient/adjoint|Adjoint)\s+frontier"
    r"|Frontier\s+Target\s*\("
    r"|Reward\s+`1\.0`\s+corresponds\s+to"
    r"|Normalized\s+reward:\s*\$r\s*="
    r")",
    re.IGNORECASE,
)
_MD_ANCHOR_SENTENCE_RE = re.compile(
    r"(?:"
    r"The published target \(`incumbent_target_score`\) is (?:[^.\n]|\.\d)+\."
    r"|The published reference plan \(`incumbent_target_score`\) scores (?:[^.\n]|\.\d)+\."
    r"|The published target costs (?:[^.\n]|\.\d)+\(incumbent_target_score\)\."
    r"|The target is \*\*\d+\*\* time units\."
    r"|Normalized progress is \([^)\n]+\)\s*/\s*(?:[^.\n]|\.\d)+\."
    r"|The published `?\([^)]+\)`? ConStellaration leaderboard reference achieves `incumbent_score = [^`]+`\."
    r"|The strictest published single-boundary ConStellaration leaderboard champion achieves `incumbent_score = [^`]+`\."
    r"|The published #1 ConStellaration leaderboard reference \(`CreativeEngineer`\) achieves `incumbent_score = [^`]+` \(`feasibility = [^`]+`\)\."
    r"|The five-ramp entries in `records\.json` publish objective values for comparison\. Their schedule parameters are not supplied\."
    r")",
)
_D049_INCUMBENT_PARA_RE = re.compile(
    r"For each grid, the verifier reports the net power and its increase over the frozen incumbent in reference_metrics\.json\.[^\n]*"
)
_D018_INCUMBENT_PARA_RE = re.compile(
    r"The historical reference uses three optimized ramps with two intermediate holds\.[^\n]*frozen incumbent[^\n]*"
)
_D684_CHAMPION_CLAUSE_RE = re.compile(
    r"Because the official 80 nm leaderboard champion already exceeds \$m = 0\.85\$,\s*",
    re.IGNORECASE,
)

# Exact upstream submission raw byte limits across DB36 tasks (audited from verifier scripts).
UPSTREAM_MAX_BYTES: dict[str, int] = {
    "D305": 5000000,
    "D525": 65536,
    "D526": 65536,
    "D561": 65536,
    "D713": 4194304,
    "D791": 8192,
    "D792": 8192,
    "D794": 131072,
    "D797": 131072,
    "D802": 131072,
    "D853": 1048576,
    "D854": 65536,
    "D858": 131072,
    "D859": 65536,
    "D860": 1048576,
    "D861": 65536,
    "D864": 65536,
}


def _scrub_json_obj(obj: Any) -> tuple[Any, bool]:
    changed = False
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for key, value in obj.items():
            if ANCHOR_JSON_KEY_RE.search(str(key)):
                changed = True
                continue
            new_val, sub_changed = _scrub_json_obj(value)
            changed = changed or sub_changed
            cleaned[key] = new_val
        return cleaned, changed
    if isinstance(obj, list):
        cleaned_list = []
        for item in obj:
            new_item, sub_changed = _scrub_json_obj(item)
            changed = changed or sub_changed
            cleaned_list.append(new_item)
        return cleaned_list, changed
    if isinstance(obj, str):
        new_str = _REWARD_FORMULA_RE.sub("", obj)
        new_str = _D561_SCORING_RE.sub(
            "Feasible designs are scored by combined overflow cost (ft³, minimize). ",
            new_str,
        )
        if new_str != obj:
            return new_str, True
    return obj, False


def scrub_oracle_anchors(task_id: str, pub_dir: Path) -> bool:
    """Strip disclosed incumbent/SOTA/frontier target anchors from public JSON and task.md."""
    changed = False
    for path in sorted(pub_dir.rglob("*.json")):
        raw = path.read_text(encoding="utf-8-sig")
        obj = json.loads(raw)
        cleaned, doc_changed = _scrub_json_obj(obj)
        # Strip legacy multi-candidate batch-envelope and stale fixed-horizon budget keys.
        if path.name == "public_spec.json" and isinstance(cleaned, dict):
            if isinstance(cleaned.get("budget"), dict) and {"rounds", "batch"} & set(cleaned["budget"]):
                del cleaned["budget"]
                doc_changed = True
            if task_id == "D903":
                sub = cleaned.get("schema")
                if isinstance(sub, dict) and "round" in sub:
                    del sub["round"]
                    doc_changed = True
                fb = cleaned.get("feedback_fields")
                if isinstance(fb, dict) and isinstance(fb.get("valid"), str) and "or round" in fb["valid"]:
                    fb["valid"] = fb["valid"].replace(" or round", "")
                    doc_changed = True
            elif task_id == "D910":
                sub = cleaned.get("schema")
                if isinstance(sub, dict) and "candidates" in sub:
                    del sub["candidates"]
                    sub["candidate"] = (
                        "single JSON object with sole field 'durations': an array of 6385 whole minutes in activity-ID order"
                    )
                    doc_changed = True
            elif task_id == "D934":
                for batch_key in ("batch_size", "rounds"):
                    if batch_key in cleaned:
                        del cleaned[batch_key]
                        doc_changed = True
                sub = cleaned.get("schema")
                if isinstance(sub, dict) and "candidates" in sub:
                    del sub["candidates"]
                    sub["candidate"] = (
                        "single JSON object with sole key 'order': a permutation of integer job IDs 1 through 100"
                    )
                    doc_changed = True
        if doc_changed:
            path.write_text(json.dumps(cleaned, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            changed = True

    task_md = pub_dir / "task.md"
    if not task_md.is_file():
        return changed
    raw_md = task_md.read_text(encoding="utf-8")
    text = raw_md
    text = re.sub(r"^##\s+Reference\s*&\s*(?:public\s+incumbent|published\s+SOTA)\s*$", "## Reference", text, flags=re.M)
    text = re.sub(r"^##\s+Reference\s+Anchors\s*\(\$S_0\$\s+and\s+Target\s+Scalar\s+\$H\$\)\s*$", "## Reference", text, flags=re.M)
    text = re.sub(
        r"^##\s+Disclosed Starter Baseline[^\n]*Published Frontier Target[^\n]*$",
        "## Disclosed Starter Baseline",
        text,
        flags=re.M,
    )
    text = re.sub(
        r"^##\s+7\.\s+Starter design,\s*target and feedback\s*$",
        "## 7. Starter design and feedback",
        text,
        flags=re.M,
    )
    text = _REWARD_FORMULA_RE.sub("", text)
    text = _D561_SCORING_RE.sub(
        "Feasible designs are scored by combined overflow cost (ft³, minimize). ",
        text,
    )
    text = _D049_INCUMBENT_PARA_RE.sub(
        "The blind external evaluator reports the physical guaranteed net cooling gain across both grids under identical design constraints.",
        text,
    )
    text = _D018_INCUMBENT_PARA_RE.sub(
        "A valid submission that passes all five peak-spacing guards is feasible and scored by its worst-case final elution time (`worst_last_elution_min`, minimize). The output reports the total oven cycle separately from the last peak.",
        text,
    )
    text = _D684_CHAMPION_CLAUSE_RE.sub("To avoid upper saturation near the ideal lossless ceiling, ", text)
    text = _MD_ANCHOR_SENTENCE_RE.sub("", text)
    text = re.sub(r"(?<=\S)  +", " ", text)

    lines = text.splitlines()
    out_lines: list[str] = []
    skip_indent: int | None = None
    for line in lines:
        stripped = line.lstrip(" ")
        indent = len(line) - len(stripped)
        if skip_indent is not None:
            if stripped == "" or indent > skip_indent:
                continue
            skip_indent = None
        if _MD_ANCHOR_BULLET_RE.match(line):
            skip_indent = indent
            continue
        if stripped.startswith("$$r(C_D) = \\frac{"):
            continue
        if re.match(r'^"(?:normalization|log_residual_scaling)"\s*:', stripped):
            continue
        out_lines.append(line)

    # Clean dangling commas inside embedded JSON blocks where the final key was removed.
    cleaned_lines: list[str] = []
    for idx, line in enumerate(out_lines):
        next_nonempty = next((ln.strip() for ln in out_lines[idx + 1 :] if ln.strip()), "")
        if next_nonempty.startswith("}") and line.rstrip().endswith(","):
            cleaned_lines.append(line.rstrip()[:-1])
        else:
            cleaned_lines.append(line)

    updated_md = "\n".join(cleaned_lines) + ("\n" if raw_md.endswith("\n") else "")
    updated_md = re.sub(r"\n{3,}", "\n\n", updated_md)
    if updated_md != raw_md:
        task_md.write_text(updated_md, encoding="utf-8")
        changed = True
    return changed


def resolve_baseline_path(
    task_id: str,
    *,
    baselines_dir: Path | None = None,
    hf_cache_dir: Path | None = None,
) -> Path | None:
    """Locate baseline.json from --baselines-dir or fall back to --local-cache / --hf-cache-dir _verifier_refs."""
    if baselines_dir is not None:
        candidate = baselines_dir / f"{task_id}.json"
        if candidate.is_file():
            return candidate
    if hf_cache_dir is not None:
        candidate = hf_cache_dir / "final_human/tasks" / task_id / "tests/_verifier_refs/baseline.json"
        if not candidate.is_file():
            raise FileNotFoundError(
                f"missing baseline reference {candidate} under --local-cache for {task_id}"
            )
        return candidate
    return None


def _contains_exact(obj: Any, target: Any) -> bool:
    if obj == target:
        return True
    if isinstance(obj, dict):
        return any(_contains_exact(v, target) for v in obj.values())
    if isinstance(obj, list):
        return any(_contains_exact(v, target) for v in obj)
    return False


def _contains_subset_dict(obj: Any, target: dict[str, Any]) -> bool:
    if isinstance(obj, dict):
        if target and all(k in obj and obj[k] == v for k, v in target.items()):
            return True
        return any(_contains_subset_dict(v, target) for v in obj.values())
    if isinstance(obj, list):
        return any(_contains_subset_dict(v, target) for v in obj)
    return False


def detect_baseline_embedding(pub_dir: Path, baseline_path: Path | None) -> tuple[bool, str]:
    """Detect whether the upstream baseline candidate is embedded in public_spec.json."""
    if baseline_path is None or not baseline_path.is_file():
        return False, "unknown"
    spec_path = pub_dir / "public_spec.json"
    if not spec_path.is_file():
        return False, "none"
    spec = json.loads(spec_path.read_text(encoding="utf-8-sig"))
    base = json.loads(baseline_path.read_text(encoding="utf-8-sig"))
    if _contains_exact(spec, base):
        return True, "exact_dict"
    if isinstance(base, dict) and _contains_subset_dict(spec, base):
        return True, "wrapped_dict"
    if isinstance(base, dict) and len(base) == 1:
        only_val = next(iter(base.values()))
        if (
            (isinstance(only_val, str) and len(only_val) >= 16)
            or (isinstance(only_val, list) and len(only_val) >= 4)
        ) and _contains_exact(spec, only_val):
            return True, "embedded_value"
    return False, "none"


def build_case_yaml(
    task: dict[str, Any],
    public_files: list[str],
    encoder_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    task_id = task["task_id"]
    case_id = task_id.lower()
    scorer_cfg: dict[str, Any] = {
        "argv": ["python3", "/opt/bench/ldm_grade.py", "--task", task_id, "{candidate}", "{report}"],
        "timeout_sec": task["timeout_sec"],
        "threads": task.get("threads", 1),
        "memory_gb": task.get("memory_gb", 8),
    }
    if task.get("shm_mb", 0) > 0:
        scorer_cfg["shm_mb"] = task["shm_mb"]
    if task.get("pids_limit", 0) > 0:
        scorer_cfg["pids_limit"] = task["pids_limit"]
    if task.get("tmpfs_exec"):
        scorer_cfg["tmpfs_exec"] = True
    max_bytes = task.get("max_bytes", UPSTREAM_MAX_BYTES.get(task_id, 262144))
    enc_params = copy.deepcopy(task["encoder_params"] if encoder_params is None else encoder_params)
    if task_id in UPSTREAM_MAX_BYTES and "max_raw_bytes" not in enc_params:
        enc_params["max_raw_bytes"] = max_bytes
    return {
        "case_id": case_id,
        "version": "1",
        "backend": "discovery_bench",
        "metric": "objective",
        "direction": task["direction"],
        "candidate": {
            "format": "json",
            "suffixes": [".json"],
            "max_bytes": max_bytes,
            "submit_max": 32,
        },
        "images": {
            "scorer": SCORER_IMAGES[task["scorer_pack"]],
            "agent": AGENT_IMAGE,
        },
        "scorer": scorer_cfg,
        "bo": {
            "encoder": {
                "name": task["encoder_name"],
                "version": f"db36-{case_id}-v1",
                "params": enc_params,
            },
            "gp": {
                "kernel": task["kernel"],
                "feature_scale_floor": 0.2,
                "min_fit": 2,
            },
            "selector": {
                "name": task["selector"],
                "beta": 2.0,
                "pool_size": 128,
                "k": 32,
                "seed": 0,
            },
        },
        "reward": {"utility": "improvement_over_incumbent"},
        "public": {
            "instruction": "public/task.md",
            "files": public_files,
            "metric_keys": ["objective"],
            "failure_reasons": ["invalid_candidate", "scorer_failed", "timeout"],
        },
        "campaign": {"rounds": 10, "leaves": 4},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default_out = Path(__file__).resolve().parents[1] / "src/ldm_rl/cases/db36"
    parser.add_argument("--out-dir", type=Path, default=default_out)
    parser.add_argument("--local-cache", "--hf-cache-dir", dest="hf_cache_dir", type=Path, default=None)
    parser.add_argument("--siblings-json", type=Path, default=None)
    parser.add_argument("--baselines-dir", type=Path, default=None)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    existing_baselines: dict[str, tuple[bool, str]] = {}
    existing_registry = args.out_dir / "registry.yaml"
    if existing_registry.is_file():
        prior = yaml.safe_load(existing_registry.read_text(encoding="utf-8")) or {}
        for row in prior.get("tasks") or []:
            mode = row.get("baseline_embed_mode")
            if isinstance(row, dict) and row.get("task_id") and mode not in (None, "unknown"):
                existing_baselines[str(row["task_id"])] = (bool(row.get("baseline_embedded")), str(mode))

    downloaded_baselines_dir: Path | None = None
    tmp_baselines_ctx: tempfile.TemporaryDirectory[str] | None = None
    if not args.skip_download:
        if args.hf_cache_dir is not None:
            for row in TASKS_36:
                _copy_task_public_from_cache(row["task_id"], args.out_dir, args.hf_cache_dir)
        else:
            token = _load_hf_token()
            siblings = None
            if args.siblings_json and args.siblings_json.is_file():
                siblings = json.loads(args.siblings_json.read_text(encoding="utf-8"))["siblings"]
            tmp_baselines_ctx = tempfile.TemporaryDirectory(prefix="db36-baselines-")
            downloaded_baselines_dir = Path(tmp_baselines_ctx.name)

            def _fetch_task_and_baseline(tid: str) -> None:
                _download_task_public(tid, args.out_dir, token, siblings)
                rel = f"final_human/tasks/{tid}/tests/_verifier_refs/baseline.json"
                if siblings is None or rel in siblings:
                    url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_COMMIT}/{rel}"
                    try:
                        (downloaded_baselines_dir / f"{tid}.json").write_bytes(_hf_get(url, token))
                    except urllib.error.HTTPError as exc:
                        if exc.code != 404:
                            raise

            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {
                    pool.submit(_fetch_task_and_baseline, row["task_id"]): row["task_id"]
                    for row in TASKS_36
                }
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()

    registry_tasks: list[dict[str, Any]] = []
    total_rewrites = 0
    total_sanitized = 0
    total_scrubbed = 0
    try:
        for task in TASKS_36:
            tid = task["task_id"]
            task_dir = args.out_dir / tid
            pub_dir = task_dir / "public"
            if not (pub_dir / "task.md").is_file():
                raise FileNotFoundError(f"missing {pub_dir / 'task.md'}")

            rewritten = rewrite_public_paths(pub_dir)
            total_rewrites += len(rewritten)
            if sanitize_submission_instructions(tid, pub_dir):
                total_sanitized += 1
            if scrub_oracle_anchors(tid, pub_dir):
                total_scrubbed += 1

            public_files = sorted(
                p.relative_to(pub_dir).as_posix()
                for p in pub_dir.rglob("*")
                if p.is_file() and p.relative_to(pub_dir).as_posix() != "task.md"
            )
            for rel in public_files:
                rel_path = Path(rel)
                if rel_path.name in FORBIDDEN_NAMES or any(part in FORBIDDEN_PARTS for part in rel_path.parts):
                    raise RuntimeError(f"forbidden file {rel!r} present in {pub_dir}")

            encoder_params = hydrate_encoder_params(task, pub_dir)
            case_doc = build_case_yaml(task, public_files, encoder_params=encoder_params)
            (task_dir / "case.yaml").write_text(
                yaml.safe_dump(case_doc, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )

            baseline_path = resolve_baseline_path(
                tid,
                baselines_dir=args.baselines_dir or downloaded_baselines_dir,
                hf_cache_dir=args.hf_cache_dir,
            )
            if baseline_path is None and tid in existing_baselines:
                embedded, embed_mode = existing_baselines[tid]
            else:
                embedded, embed_mode = detect_baseline_embedding(pub_dir, baseline_path)
            registry_tasks.append({
                "task_id": tid,
                "case_id": tid.lower(),
                "case_path": f"{tid}/case.yaml",
                "source": task["source"],
                "split": task["split"],
                "discipline": task["discipline"],
                "direction": task["direction"],
                "scorer_pack": task["scorer_pack"],
                "scorer_image": SCORER_IMAGES[task["scorer_pack"]],
                "bo_family": task["bo_family"],
                "encoder": task["encoder_name"],
                "kernel": task["kernel"],
                "selector": task["selector"],
                "baseline_embedded": embedded,
                "baseline_embed_mode": embed_mode,
                "upstream_agent_python": "3.12" if tid in _UPSTREAM_PY312_AGENTS else "3.11",
                "hf_commit": HF_COMMIT,
            })
    finally:
        if tmp_baselines_ctx is not None:
            tmp_baselines_ctx.cleanup()

    registry = {
        "schema_version": 1,
        "hf_repo": HF_REPO,
        "hf_commit": HF_COMMIT,
        "agent_image": AGENT_IMAGE,
        "agent_python": "3.11",
        "agent_python_note": (
            "Unified agent image uses Python 3.11 (upstream D794, D797, and D802 agent Dockerfiles "
            "used Python 3.12; all 36 agent payloads require only pure numpy/scipy/pandas/scikit-learn/"
            "rdkit/networkx (opencv-python-headless and imageruler remain available)."
        ),
        "scorer_images": SCORER_IMAGES,
        "counts": {
            "total": len(registry_tasks),
            "train": sum(1 for row in registry_tasks if row["split"] == "train"),
            "eval": sum(1 for row in registry_tasks if row["split"] == "eval"),
            "final51": sum(1 for row in registry_tasks if row["source"] == "final51"),
            "final_new": sum(1 for row in registry_tasks if row["source"] == "final_new"),
            "baseline_embedded": sum(1 for row in registry_tasks if row["baseline_embedded"]),
            "baseline_embedded_exact_dict": sum(
                1 for row in registry_tasks if row["baseline_embed_mode"] == "exact_dict"
            ),
        },
        "tasks": registry_tasks,
    }
    (args.out_dir / "registry.yaml").write_text(
        yaml.safe_dump(registry, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(
        f"DB36 sync complete: {len(registry_tasks)} cases, "
        f"{registry['counts']['train']} train / {registry['counts']['eval']} eval, "
        f"{registry['counts']['final51']} final51 / {registry['counts']['final_new']} final_new, "
        f"baseline_embedded={registry['counts']['baseline_embedded']}/{len(registry_tasks)} "
        f"(exact_dict={registry['counts']['baseline_embedded_exact_dict']}), "
        f"rewritten_refs={total_rewrites}, sanitized_instructions={total_sanitized}, "
        f"scrubbed_anchors={total_scrubbed}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
