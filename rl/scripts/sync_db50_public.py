#!/usr/bin/env python3
"""Sync Discovery-Bench 50-task public views, case.yaml files, and registry.yaml.

Downloads only ``final/tasks/<ID>/environment/payload/*`` and
``final/tasks/<ID>/instruction.md`` (written as ``public/task.md``) from the
pinned HuggingFace commit, rewrites ``/opt/bench/<file>`` paths to
``/workspace/inputs/public/<file>``, validates zero verifier/incumbent leakage,
and generates declarative ``case.yaml`` and ``registry.yaml`` manifests.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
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
HF_COMMIT = "9731468090b6d43b7a1e1544b71dc46f1ac3ba73"
AGENT_IMAGE = "ldmrl-db50-agent:v1"

SCORER_IMAGES = {
    "S1": "ldmrl-scorer-pysci-np2:v1",
    "S2": "ldmrl-scorer-pysci-np1:v1",
    "S3": "ldmrl-scorer-bio-rna:v1",
    "S4": "ldmrl-scorer-chem-mol:v1",
    "S5": "ldmrl-scorer-aero-struct:v1",
    "S6": "ldmrl-scorer-fusion-jax:v1",
    "S7": "ldmrl-scorer-py312-optics:v1",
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
    r"(?:sole field\s+`?candidates`?"
    r"|single (?:key|field)\s+`?candidates`?"
    r"|one field,\s+`?candidates`?"
    r"|containing only\s+`?candidates`?"
    r"|candidates array of\s+(?:eight|32)"
    r"|array of (?:exactly )?32 (?:objects|candidates)"
    r"|list of (?:exactly )?32 plans"
    r'|use\s+`?\{"candidates"\s*:\s*\[)',
    re.IGNORECASE,
)

# Exact per-task replacements removing legacy batch {"candidates": [...]} instructions
# so every task.md explicitly specifies ldm-rl's single-candidate-per-file submission contract.
_SUBMISSION_REWRITES: dict[str, tuple[tuple[str, str], ...]] = {
    "D901": (
        (
            "For this round, write exactly 32 designs to `/workspace/candidate.json`. "
            "Use a JSON object with the single key `candidates` containing an array of 32 objects "
            "in the format shown above. Each design has the single key `sites` containing its 61 site IDs.",
            "For each candidate you submit in this round, write a separate UTF-8 JSON file containing "
            "**one single candidate object** in the format shown above—sole key `sites` containing "
            "61 distinct site IDs in 1..79 (for example `{\"sites\": [...]}`). Do **not** wrap designs "
            "inside a `{\"candidates\": [...]}` array envelope; submit multiple separate single-candidate "
            "`.json` files via `submit_candidates`.",
        ),
    ),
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
            "Malformed JSON or a wrong batch envelope yields one rejection. "
            "A bad plan in a well-formed batch loses its own slot.",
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
    "D525": (
        (
            "Write UTF-8 JSON to `/workspace/candidate.json`. To submit one design, use "
            "`{\"sequence\":\"<full sequence>\"}`. To submit a round, use "
            "`{\"candidates\":[{\"sequence\":\"<full sequence>\"}, ...]}` and include exactly eight "
            "distinct new designs. The placeholder and ellipsis stand for your actual bases and remaining "
            "entries. Use the documented keys only. When a suite runner explicitly requests separate "
            "files, write one single-design object per requested slot.",
            "Write one UTF-8 JSON file per candidate containing **one single design object** directly: "
            "`{\"sequence\":\"<full sequence>\"}`. Use the documented `sequence` key only and do **not** "
            "wrap designs in a `{\"candidates\": [...]}` array envelope; submit multiple separate "
            "single-design `.json` files via `submit_candidates`.",
        ),
    ),
    "D560": (
        (
            "The two-round black-box protocol accepts an object with a candidates array of eight "
            "complete designs per round. An individual candidate can also be replayed directly. "
            "The host returns all eight observations before the next round.",
            "Write one UTF-8 JSON file per candidate containing **one single pump-schedule object** "
            "directly (keys `B1`..`B6`, `B2b`); do **not** wrap designs in a `{\"candidates\": [...]}` "
            "array envelope. Submit multiple separate single-design `.json` files via `submit_candidates`.",
        ),
    ),
    "D562": (
        (
            "Submit a JSON object with times_min and methanol_pct in /workspace/candidate.json for "
            "individual evaluation, or a candidates array of exactly eight complete designs for a round. "
            "The external evaluator returns the observations after all eight submissions. Each interface "
            "has two rounds. A rejected submission consumes its slot.",
            "Write one UTF-8 JSON file per candidate containing **one single JSON object** with "
            "`times_min` and `methanol_pct` directly (do **not** wrap designs in a "
            "`{\"candidates\": [...]}` array envelope); submit multiple separate single-design `.json` "
            "files via `submit_candidates`.",
        ),
    ),
    "D564": (
        (
            "Submit one complete design as JSON to /workspace/candidate.json or a batch with the single "
            "field candidates containing eight complete designs. Feedback is returned by the independent "
            "verifier after a round. Each interface has two rounds. Every submitted design consumes one slot.",
            "Write one UTF-8 JSON file per candidate containing **one single complete design JSON object** "
            "with sole field `salt_M` directly (do **not** wrap designs in a `{\"candidates\": [...]}` "
            "array envelope); submit multiple separate single-design `.json` files via `submit_candidates`.",
        ),
    ),
}

_UPSTREAM_PY312_AGENTS = frozenset({"D794", "D802"})

# Ordered 50-task catalog matching docs/reports/db50-bo-images-plan-20261211.md §1.2
TASKS_50: list[dict[str, Any]] = [
    # S1: ldmrl-scorer-pysci-np2:v1 (14)
    {
        "task_id": "D304", "source": "final51", "discipline": "Astrodynamics (Cassini2)",
        "direction": "minimize", "bo_family": "cont_low", "kernel": "ard_matern52",
        "selector": "ucb_kb", "scorer_pack": "S1", "split": "train", "timeout_sec": 180,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {"mode": "flat_list", "key": "x", "length": 22, "bounds_file": "bounds.json"},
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
        "task_id": "D564", "source": "final51", "discipline": "Prep Chromatography",
        "direction": "maximize", "bo_family": "cont_low", "kernel": "ard_matern52",
        "selector": "ucb_kb", "scorer_pack": "S1", "split": "train", "timeout_sec": 180,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {"mode": "flat_list", "key": "salt_M", "length": 24},
    },
    {
        "task_id": "D761", "source": "final_new", "discipline": "Wave Energy Array",
        "direction": "maximize", "bo_family": "cont_low", "kernel": "ard_matern52",
        "selector": "ucb_kb", "scorer_pack": "S1", "split": "train", "timeout_sec": 180,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {"mode": "flat_list", "key": "buoy_coords_over_a", "length": 14, "shape": [7, 2]},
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
        "task_id": "D853", "source": "final_new", "discipline": "Medical Physics (Brachy)",
        "direction": "minimize", "bo_family": "cont_high", "kernel": "matern52",
        "selector": "ts_batch", "scorer_pack": "S1", "split": "train", "timeout_sec": 180,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {"mode": "flat_list", "key": "dwell_times", "length": 55},
    },
    {
        "task_id": "D900", "source": "final_new", "discipline": "Astrodynamics (Messenger)",
        "direction": "maximize", "bo_family": "cont_low", "kernel": "ard_matern52",
        "selector": "ucb_kb", "scorer_pack": "S1", "split": "eval", "timeout_sec": 180,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {"mode": "flat_list", "key": "trajectory_params", "length": 26},
    },
    {
        "task_id": "D901", "source": "final_new", "discipline": "Wind Site Selection",
        "direction": "minimize", "bo_family": "subset", "kernel": "tanimoto",
        "selector": "ucb_kb", "scorer_pack": "S1", "split": "train", "timeout_sec": 180,
        "encoder_name": "DiscreteSubsetEncoder",
        "encoder_params": {
            "mode": "unsigned_ids",
            "key": "sites",
            "id_start": 1,
            "universe_size": 79,
            "min_count": 61,
            "max_count": 61,
        },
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
        "task_id": "D912", "source": "final_new", "discipline": "Robotics Quadruped",
        "direction": "maximize", "bo_family": "cont_high", "kernel": "grouped_ard_matern52",
        "selector": "ts_batch", "scorer_pack": "S1", "split": "train", "timeout_sec": 180,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {
            "mode": "concat_lists",
            "group_by_field": True,
            "fields": [
                {"key": "morphology_pd", "length": 8},
                {"key": "imu_reflex", "length": 8},
                {"key": "cpg_gait", "length": 32},
            ],
        },
    },
    {
        "task_id": "D913", "source": "final_new", "discipline": "RF Patch Antenna",
        "direction": "maximize", "bo_family": "cont_low", "kernel": "grouped_ard_matern52",
        "selector": "ucb_kb", "scorer_pack": "S1", "split": "eval", "timeout_sec": 300,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {
            "mode": "concat_lists",
            "group_by_field": True,
            "fields": [
                {"key": "patch_feed", "length": 8},
                {"key": "slots", "length": 12, "shape": [3, 4]},
                {"key": "parasitics", "length": 12, "shape": [3, 4]},
            ],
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
        "task_id": "D919", "source": "final_new", "discipline": "RF Analog IC LNA",
        "direction": "maximize", "bo_family": "cont_low", "kernel": "ard_matern52",
        "selector": "ucb_kb", "scorer_pack": "S1", "split": "train", "timeout_sec": 180,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {"mode": "flat_list", "key": "lna_params", "length": 32},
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
    # S2: ldmrl-scorer-pysci-np1:v1 (6)
    {
        "task_id": "D049", "source": "final51", "discipline": "Radiative Cooling Film",
        "direction": "maximize", "bo_family": "mixed", "kernel": "additive_cat_matern52",
        "selector": "ucb_kb", "scorer_pack": "S2", "split": "train", "timeout_sec": 180,
        "encoder_name": "MixedVectorEncoder",
        "encoder_params": {
            "mode": "d049_layers",
            "key": "layers",
            "max_layers": 7,
            "materials": ["Al2O3", "HfO2", "SiC", "SiO2", "SiN", "MgF2", "TiO2"],
        },
    },
    {
        "task_id": "D218", "source": "final51", "discipline": "WaveStar WEC Control",
        "direction": "maximize", "bo_family": "cont_low", "kernel": "ard_matern52",
        "selector": "ei_kb", "scorer_pack": "S2", "split": "train", "timeout_sec": 180,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {
            "mode": "d218_iss",
            "outer_keys": ["ISS1", "ISS2", "ISS3"],
            "scalar_keys": ["damping", "stiffness"],
            "filters_key": "filters",
            "max_filters": 3,
        },
    },
    {
        "task_id": "D313", "source": "final51", "discipline": "IEA37 Wind Layout",
        "direction": "maximize", "bo_family": "cont_high", "kernel": "matern52",
        "selector": "ts_batch", "scorer_pack": "S2", "split": "train", "timeout_sec": 180,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {"mode": "flat_list", "key": "turbines", "length": 72, "shape": [36, 2]},
    },
    {
        "task_id": "D533", "source": "final51", "discipline": "Power Grid PSS",
        "direction": "maximize", "bo_family": "cont_high", "kernel": "grouped_ard_matern52",
        "selector": "ts_batch", "scorer_pack": "S2", "split": "train", "timeout_sec": 180,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {
            "mode": "nested_dict_keys",
            "root_key": "units",
            "outer_keys": [f"G{i}" for i in range(1, 17)],
            "inner_keys": ["K", "T1", "T2", "T3", "T4"],
            "log_inner_keys": ["T1", "T2", "T3", "T4"],
            "group_by_inner": True,
        },
    },
    {
        "task_id": "D827", "source": "final_new", "discipline": "Quantum CZ Gate",
        "direction": "maximize", "bo_family": "cont_high", "kernel": "grouped_ard_matern52",
        "selector": "ts_batch", "scorer_pack": "S2", "split": "eval", "timeout_sec": 180,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {
            "mode": "concat_lists",
            "group_by_field": True,
            "fields": [
                {"key": "u1x", "length": 12},
                {"key": "u1y", "length": 12},
                {"key": "u2x", "length": 12},
                {"key": "u2y", "length": 12},
                {"key": "dz1", "length": 12},
            ],
        },
    },
    {
        "task_id": "D830", "source": "final_new", "discipline": "IEEE 118 SC-ACOPF",
        "direction": "minimize", "bo_family": "mixed", "kernel": "additive_cat_matern52",
        "selector": "ts_batch", "scorer_pack": "S2", "split": "train", "timeout_sec": 180,
        "encoder_name": "MixedVectorEncoder",
        "encoder_params": {
            "mode": "d830_acopf",
            "continuous_fields": [
                {"key": "gen_p_mw", "length": 53},
                {"key": "gen_vm_pu", "length": 53},
                {"key": "slack_vm_pu", "length": 1},
            ],
            "discrete_fields": [{"key": "trafo_tap_pos", "length": 13}],
        },
    },
    # S3: ldmrl-scorer-bio-rna:v1 (8)
    {
        "task_id": "D305", "source": "final51", "discipline": "RNA Eterna100 (400nt)",
        "direction": "minimize", "bo_family": "rna_seq", "kernel": "additive_cat_matern52",
        "selector": "ucb_kb", "scorer_pack": "S3", "split": "train", "timeout_sec": 180,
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
        "task_id": "D507", "source": "final51", "discipline": "RNA FMN Riboswitch (74nt)",
        "direction": "maximize", "bo_family": "rna_seq", "kernel": "additive_cat_matern52",
        "selector": "ucb_kb", "scorer_pack": "S3", "split": "train", "timeout_sec": 180,
        "encoder_name": "RNASequenceEncoder",
        "encoder_params": {
            "mode": "nucleotide",
            "seq_key": "sequence",
            "length": 74,
            "structure_file": "public_spec.json",
            "structure_key": "both_constraint",
        },
    },
    {
        "task_id": "D713", "source": "final_new", "discipline": "Metabolic Knockouts",
        "direction": "maximize", "bo_family": "subset", "kernel": "tanimoto",
        "selector": "ucb_kb", "scorer_pack": "S3", "split": "train", "timeout_sec": 300,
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
        "task_id": "D767", "source": "final51", "discipline": "E. coli Mixed KO+Reg",
        "direction": "maximize", "bo_family": "subset_signed", "kernel": "additive_tanimoto_matern52",
        "selector": "ucb_kb", "scorer_pack": "S3", "split": "eval", "timeout_sec": 300,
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
        "task_id": "D914", "source": "final_new", "discipline": "Protein Eng (36aa)",
        "direction": "maximize", "bo_family": "protein_seq", "kernel": "additive_cat_matern52",
        "selector": "ucb_kb", "scorer_pack": "S3", "split": "train", "timeout_sec": 180,
        "encoder_name": "ProteinSequenceEncoder",
        "encoder_params": {"seq_key": "sequence_36", "length": 36},
    },
    {
        "task_id": "D920", "source": "final_new", "discipline": "Genome Metabolic Eng",
        "direction": "maximize", "bo_family": "subset", "kernel": "tanimoto",
        "selector": "ucb_kb", "scorer_pack": "S3", "split": "train", "timeout_sec": 180,
        "encoder_name": "DiscreteSubsetEncoder",
        "encoder_params": {
            "mode": "unsigned_names",
            "key": "knockout_reactions",
            "vocab_file": "public_spec.json",
            "vocab_key": "candidate_reactions",
            "min_count": 1,
            "max_count": 8,
        },
    },
    {
        "task_id": "D921", "source": "final_new", "discipline": "Synthetic RNA Switch (80nt)",
        "direction": "maximize", "bo_family": "rna_seq", "kernel": "additive_cat_matern52",
        "selector": "ucb_kb", "scorer_pack": "S3", "split": "eval", "timeout_sec": 180,
        "encoder_name": "RNASequenceEncoder",
        "encoder_params": {"mode": "nucleotide", "seq_key": "rna_sequence", "length": 80},
    },
    {
        "task_id": "D956", "source": "final_new", "discipline": "Synonymous mRNA (720nt)",
        "direction": "maximize", "bo_family": "rna_codon", "kernel": "additive_cat_matern52",
        "selector": "ucb_kb", "scorer_pack": "S3", "split": "train", "timeout_sec": 180,
        "encoder_name": "RNASequenceEncoder",
        "encoder_params": {
            "mode": "synonymous_codon",
            "seq_key": "mrna_sequence",
            "length": 720,
            "codon_usage_file": "codon_usage_human.csv",
        },
    },
    # S4: ldmrl-scorer-chem-mol:v1 (9)
    {
        "task_id": "D512", "source": "final51", "discipline": "OPV Donor Molecule",
        "direction": "maximize", "bo_family": "smiles", "kernel": "additive_tanimoto_matern52",
        "selector": "ucb_kb", "scorer_pack": "S4", "split": "train", "timeout_sec": 180,
        "encoder_name": "MolecularSMILESEncoder",
        "encoder_params": {"mode": "single", "smiles_key": "smiles", "fp_bits": 512, "fp_radius": 2},
    },
    {
        "task_id": "D513", "source": "final51", "discipline": "OPV Acceptor Molecule",
        "direction": "maximize", "bo_family": "smiles", "kernel": "additive_tanimoto_matern52",
        "selector": "ucb_kb", "scorer_pack": "S4", "split": "train", "timeout_sec": 180,
        "encoder_name": "MolecularSMILESEncoder",
        "encoder_params": {"mode": "single", "smiles_key": "smiles", "fp_bits": 512, "fp_radius": 2},
    },
    {
        "task_id": "D514", "source": "final51", "discipline": "1SYH Drug Docking",
        "direction": "minimize", "bo_family": "smiles", "kernel": "additive_tanimoto_matern52",
        "selector": "ucb_kb", "scorer_pack": "S4", "split": "train", "timeout_sec": 180,
        "encoder_name": "MolecularSMILESEncoder",
        "encoder_params": {"mode": "single", "smiles_key": "smiles", "fp_bits": 512, "fp_radius": 2},
    },
    {
        "task_id": "D515", "source": "final51", "discipline": "4LDE GPCR Docking",
        "direction": "minimize", "bo_family": "smiles", "kernel": "additive_tanimoto_matern52",
        "selector": "ucb_kb", "scorer_pack": "S4", "split": "train", "timeout_sec": 180,
        "encoder_name": "MolecularSMILESEncoder",
        "encoder_params": {"mode": "single", "smiles_key": "smiles", "fp_bits": 512, "fp_radius": 2},
    },
    {
        "task_id": "D516", "source": "final51", "discipline": "6Y2F Mpro Docking",
        "direction": "minimize", "bo_family": "smiles", "kernel": "additive_tanimoto_matern52",
        "selector": "ucb_kb", "scorer_pack": "S4", "split": "eval", "timeout_sec": 180,
        "encoder_name": "MolecularSMILESEncoder",
        "encoder_params": {"mode": "single", "smiles_key": "smiles", "fp_bits": 512, "fp_radius": 2},
    },
    {
        "task_id": "D717", "source": "final51", "discipline": "Pure Fluid + Process",
        "direction": "maximize", "bo_family": "smiles_proc", "kernel": "additive_tanimoto_matern52",
        "selector": "ucb_kb", "scorer_pack": "S4", "split": "train", "timeout_sec": 180,
        "encoder_name": "MolecularSMILESEncoder",
        "encoder_params": {
            "mode": "smiles_process",
            "smiles_key": "smiles",
            "process_keys": ["t_cond_K", "t_evap_K", "dt_superheat_K"],
            "fp_bits": 512,
            "fp_radius": 2,
        },
    },
    {
        "task_id": "D718", "source": "final51", "discipline": "Binary Mixture + Proc",
        "direction": "maximize", "bo_family": "smiles_mix", "kernel": "additive_tanimoto_matern52",
        "selector": "ucb_kb", "scorer_pack": "S4", "split": "train", "timeout_sec": 180,
        "encoder_name": "MolecularSMILESEncoder",
        "encoder_params": {
            "mode": "binary_mixture",
            "smiles_pair_key": "smiles_pair",
            "mole_fraction_key": "mole_fraction_1",
            "process_keys": ["p_cond_bar", "p_evap_bar", "dt_superheat_K", "mole_fraction_1"],
            "fp_bits": 512,
            "fp_radius": 2,
        },
    },
    {
        "task_id": "D791", "source": "final51", "discipline": "DOCKSTRING JAK2/LCK",
        "direction": "minimize", "bo_family": "smiles", "kernel": "additive_tanimoto_matern52",
        "selector": "ucb_kb", "scorer_pack": "S4", "split": "train", "timeout_sec": 600,
        "encoder_name": "MolecularSMILESEncoder",
        "encoder_params": {"mode": "single", "smiles_key": "smiles", "fp_bits": 512, "fp_radius": 2},
    },
    {
        "task_id": "D792", "source": "final51", "discipline": "DOCKSTRING PPAR",
        "direction": "minimize", "bo_family": "smiles", "kernel": "additive_tanimoto_matern52",
        "selector": "ucb_kb", "scorer_pack": "S4", "split": "train", "timeout_sec": 600,
        "encoder_name": "MolecularSMILESEncoder",
        "encoder_params": {"mode": "single", "smiles_key": "smiles", "fp_bits": 512, "fp_radius": 2},
    },
    # S5: ldmrl-scorer-aero-struct:v1 (5)
    {
        "task_id": "D517", "source": "final51", "discipline": "Transonic NACA0012 (SU2)",
        "direction": "minimize", "bo_family": "cont_low", "kernel": "ard_matern52",
        "selector": "ucb_kb", "scorer_pack": "S5", "split": "train", "timeout_sec": 300,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {"mode": "flat_list", "key": "hicks_henne", "length": 38},
    },
    {
        "task_id": "D518", "source": "final51", "discipline": "Lifting NACA0012 (SU2)",
        "direction": "minimize", "bo_family": "cont_low", "kernel": "ard_matern52",
        "selector": "ucb_kb", "scorer_pack": "S5", "split": "train", "timeout_sec": 300,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {"mode": "flat_list", "key": "hicks_henne", "length": 38},
    },
    {
        "task_id": "D689", "source": "final51", "discipline": "Viscous RAE2822 (SU2)",
        "direction": "minimize", "bo_family": "cont_low", "kernel": "ard_matern52",
        "selector": "ucb_kb", "scorer_pack": "S5", "split": "eval", "timeout_sec": 300,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {"mode": "flat_list", "key": "dv", "length": 38},
    },
    {
        "task_id": "D834", "source": "final_new", "discipline": "NLF Airfoil (XFoil)",
        "direction": "minimize", "bo_family": "cont_low", "kernel": "grouped_ard_matern52",
        "selector": "ucb_kb", "scorer_pack": "S5", "split": "train", "timeout_sec": 180,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {
            "mode": "concat_lists",
            "group_by_field": True,
            "fields": [{"key": "cst_upper", "length": 16}, {"key": "cst_lower", "length": 16}],
        },
    },
    {
        "task_id": "D839", "source": "final_new", "discipline": "Seismic Retrofit",
        "direction": "minimize", "bo_family": "cont_low", "kernel": "grouped_ard_matern52",
        "selector": "ucb_kb", "scorer_pack": "S5", "split": "train", "timeout_sec": 180,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {
            "mode": "concat_lists",
            "group_by_field": True,
            "fields": [
                {"key": "col_ext_scale", "length": 8},
                {"key": "col_int_scale", "length": 8},
                {"key": "beam_scale", "length": 8},
                {"key": "viscous_damper_c", "length": 8},
                {"key": "brb_fy_mn", "length": 8},
            ],
        },
    },
    # S6: ldmrl-scorer-fusion-jax:v1 (4)
    {
        "task_id": "D682", "source": "final51", "discipline": "Stellarator Coils",
        "direction": "maximize", "bo_family": "cont_high", "kernel": "grouped_ard_matern52",
        "selector": "ts_batch", "scorer_pack": "S6", "split": "train", "timeout_sec": 180,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {
            "mode": "flat_list",
            "key": "coils_fourier",
            "length": 60,
            "shape": [4, 15],
            "groups": [list(range(i * 15, (i + 1) * 15)) for i in range(4)],
        },
    },
    {
        "task_id": "D684", "source": "final51", "discipline": "Silicon Photonics Grid",
        "direction": "maximize", "bo_family": "binary_grid", "kernel": "additive_tanimoto_matern52",
        "selector": "ucb_kb", "scorer_pack": "S6", "split": "train", "timeout_sec": 300,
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
        "task_id": "D794", "source": "final51", "discipline": "ConStellaration QI",
        "direction": "maximize", "bo_family": "cont_high", "kernel": "matern52",
        "selector": "ts_batch", "scorer_pack": "S6", "split": "train", "timeout_sec": 420,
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
        "task_id": "D802", "source": "final51", "discipline": "ConStellaration MHD",
        "direction": "maximize", "bo_family": "cont_high", "kernel": "matern52",
        "selector": "ts_batch", "scorer_pack": "S6", "split": "train", "timeout_sec": 420,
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
    # S7: ldmrl-scorer-py312-optics:v1 (4)
    {
        "task_id": "D525", "source": "final51", "discipline": "RNA Fractal-3 (119nt)",
        "direction": "maximize", "bo_family": "rna_seq", "kernel": "additive_cat_matern52",
        "selector": "ucb_kb", "scorer_pack": "S7", "split": "train", "timeout_sec": 180,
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
        "task_id": "D560", "source": "final51", "discipline": "Water Pump Schedule",
        "direction": "minimize", "bo_family": "binary_sched", "kernel": "additive_tanimoto_matern52",
        "selector": "ucb_kb", "scorer_pack": "S7", "split": "train", "timeout_sec": 180,
        "encoder_name": "BinaryStructureEncoder",
        "encoder_params": {
            "mode": "pump_bitstrings",
            "keys": ["B1", "B2", "B3", "B4", "B5", "B6", "B2b"],
            "bits_per_key": 24,
        },
    },
    {
        "task_id": "D793", "source": "final51", "discipline": "DeepLens 80-deg 6P",
        "direction": "minimize", "bo_family": "cont_high", "kernel": "matern52",
        "selector": "ts_batch", "scorer_pack": "S7", "split": "eval", "timeout_sec": 180,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {"mode": "flat_list", "key": "params", "length": 108},
    },
    {
        "task_id": "D801", "source": "final51", "discipline": "DeepLens 68-deg 6P",
        "direction": "minimize", "bo_family": "cont_high", "kernel": "matern52",
        "selector": "ts_batch", "scorer_pack": "S7", "split": "train", "timeout_sec": 180,
        "encoder_name": "ContinuousVectorEncoder",
        "encoder_params": {"mode": "flat_list", "key": "params", "length": 108},
    },
]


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
    prefix = f"final/tasks/{task_id}/environment/payload/"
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
    task_root = cache_dir / "final/tasks" / task_id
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
    inst_url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_COMMIT}/final/tasks/{task_id}/instruction.md"
    (pub / "task.md").write_bytes(_hf_get(inst_url, token))
    payload_files = _list_payload_files(task_id, token, siblings=siblings)
    for rel in payload_files:
        rel_path = Path(rel)
        if rel_path.name in FORBIDDEN_NAMES or any(part in FORBIDDEN_PARTS for part in rel_path.parts):
            raise RuntimeError(f"forbidden file {rel!r} found in {task_id} payload")
        encoded = urllib.parse.quote(f"final/tasks/{task_id}/environment/payload/{rel}", safe="/")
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
    """Rewrite legacy multi-candidate {"candidates":[...]} task.md rules to single-candidate files."""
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
    r"(incumbent|published_sota|frontier_target|published_frontier|frozen_record|"
    r"best_known|oracle_|log_residual_scaling|normalization)",
    re.IGNORECASE,
)
_REWARD_FORMULA_RE = re.compile(
    r"\s*Only feasible designs earn normalized reward\.\s*reward=\([^)]+\)/\([^)]+\),\s*uncapped\.",
    re.IGNORECASE,
)
_MD_ANCHOR_BULLET_RE = re.compile(
    r"^\s*[-*]\s+(?:\*\*)?(?:"
    r"Published\s+(?:incumbent|SOTA|Incumbent\s+Target|Human\s+Frontier|Same-Protocol\s+Frontier|"
    r"Method\s+Frontier|reference\s*\(`reward\s*=\s*1\.0`\))"
    r"|Official\s+`invrs-io/leaderboard`\s+Published\s+Frontier"
    r"|Dated\s+Same-Protocol\s+Incumbent\s+Target"
    r"|Converged\s+gradient/adjoint\s+frontier"
    r"|Reward\s+`1\.0`\s+corresponds\s+to"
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
    r")",
)
_D049_INCUMBENT_PARA_RE = re.compile(
    r"For each grid, the verifier reports the net power and its increase over the frozen incumbent in reference_metrics\.json\.[^\n]*"
)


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
        if doc_changed:
            path.write_text(json.dumps(cleaned, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            changed = True

    task_md = pub_dir / "task.md"
    if not task_md.is_file():
        return changed
    raw_md = task_md.read_text(encoding="utf-8")
    text = raw_md
    text = re.sub(r"^##\s+Reference\s*&\s*(?:public\s+incumbent|published\s+SOTA)\s*$", "## Reference", text, flags=re.M)
    text = re.sub(
        r"^##\s+Disclosed Starter Baseline[^\n]*Published Frontier Target[^\n]*$",
        "## Disclosed Starter Baseline",
        text,
        flags=re.M,
    )
    text = _REWARD_FORMULA_RE.sub("", text)
    text = _D049_INCUMBENT_PARA_RE.sub(
        "The blind external evaluator reports the physical guaranteed net cooling gain across both grids under identical design constraints.",
        text,
    )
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
            # If removing this line leaves a dangling comma before a closing brace, clean on pass below.
            continue
        out_lines.append(line)

    # Clean dangling commas inside embedded JSON blocks where the final key was removed.
    cleaned_lines: list[str] = []
    for idx, line in enumerate(out_lines):
        next_nonempty = next((ln.strip() for ln in out_lines[idx + 1:] if ln.strip()), "")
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
    """Locate baseline.json from --baselines-dir or fall back to --hf-cache-dir _verifier_refs."""
    if baselines_dir is not None:
        candidate = baselines_dir / f"{task_id}.json"
        if candidate.is_file():
            return candidate
    if hf_cache_dir is not None:
        candidate = hf_cache_dir / "final/tasks" / task_id / "tests/_verifier_refs/baseline.json"
        if not candidate.is_file():
            raise FileNotFoundError(
                f"missing baseline reference {candidate} under --hf-cache-dir for {task_id}"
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
        if isinstance(only_val, str) and len(only_val) >= 16 and _contains_exact(spec, only_val):
            return True, "embedded_value"
    return False, "none"


def build_case_yaml(task: dict[str, Any], public_files: list[str]) -> dict[str, Any]:
    task_id = task["task_id"]
    case_id = task_id.lower()
    return {
        "case_id": case_id,
        "version": "1",
        "backend": "discovery_bench",
        "metric": "objective",
        "direction": task["direction"],
        "candidate": {
            "format": "json",
            "suffixes": [".json"],
            "max_bytes": 262144,
            "submit_max": 32,
        },
        "images": {
            "scorer": SCORER_IMAGES[task["scorer_pack"]],
            "agent": AGENT_IMAGE,
        },
        "scorer": {
            "argv": ["python3", "/opt/bench/ldm_grade.py", "--task", task_id, "{candidate}", "{report}"],
            "timeout_sec": task["timeout_sec"],
            "threads": 1,
        },
        "bo": {
            "encoder": {
                "name": task["encoder_name"],
                "version": f"db50-{case_id}-v1",
                "params": task["encoder_params"],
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
    default_out = Path(__file__).resolve().parents[1] / "src/ldm_rl/cases/db50"
    parser.add_argument("--out-dir", type=Path, default=default_out)
    parser.add_argument("--hf-cache-dir", type=Path, default=None)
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
            for row in TASKS_50:
                _copy_task_public_from_cache(row["task_id"], args.out_dir, args.hf_cache_dir)
        else:
            token = _load_hf_token()
            siblings = None
            if args.siblings_json and args.siblings_json.is_file():
                siblings = json.loads(args.siblings_json.read_text(encoding="utf-8"))["siblings"]
            tmp_baselines_ctx = tempfile.TemporaryDirectory(prefix="db50-baselines-")
            downloaded_baselines_dir = Path(tmp_baselines_ctx.name)
            def _fetch_task_and_baseline(tid: str) -> None:
                _download_task_public(tid, args.out_dir, token, siblings)
                rel = f"final/tasks/{tid}/tests/_verifier_refs/baseline.json"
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
                    for row in TASKS_50
                }
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()

    registry_tasks: list[dict[str, Any]] = []
    total_rewrites = 0
    total_sanitized = 0
    total_scrubbed = 0
    try:
        for task in TASKS_50:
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

            case_doc = build_case_yaml(task, public_files)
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
            "Unified agent image uses Python 3.11 (upstream D794 and D802 agent Dockerfiles used Python 3.12; "
            "all 50 agent payloads require only pure numpy/scipy/pandas/scikit-learn/rdkit/networkx)."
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
        f"DB50 sync complete: {len(registry_tasks)} cases, "
        f"{registry['counts']['train']} train / {registry['counts']['eval']} eval, "
        f"{registry['counts']['final51']} final51 / {registry['counts']['final_new']} final_new, "
        f"baseline_embedded={registry['counts']['baseline_embedded']}/50 "
        f"(exact_dict={registry['counts']['baseline_embedded_exact_dict']}), "
        f"rewritten_refs={total_rewrites}, sanitized_instructions={total_sanitized}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
