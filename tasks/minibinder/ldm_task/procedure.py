"""Shared runner entry point for the minibinder assay task."""

import argparse
from pathlib import Path

from ldm_tts.contracts import (
    AcquisitionSpec, CandidateDomainSpec, LDMTaskSpec, ObjectiveSpec, ReservoirExpansionSpec,
    ReservoirSpec, ResponseSpaceSpec, SurrogateSpaceSpec,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mock", "dry", "wet"), default="dry")
    parser.add_argument("--campaign-id", default="minibinder-wp01")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/minibinder-wp01"))
    parser.add_argument("--target-construct", default="mock-target-v1")
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--per-round", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wait-seconds", type=float)
    parser.add_argument("--embedded", action="store_true")
    parser.add_argument("--dashboard-port", type=int)
    parser.add_argument("--dashboard-bind", default="127.0.0.1")
    parser.add_argument("--dashboard-public-host")
    parser.add_argument("--dashboard-tls-cert", type=Path)
    parser.add_argument("--dashboard-tls-key", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def describe_ldm_task(args):
    return LDMTaskSpec(
        task="minibinder",
        candidate_domain=CandidateDomainSpec(
            "minibinder", "amino_acid_sequence", None, "Canonical mature single-chain sequence",
            {"min_length": 40, "max_length": 100, "alphabet": "ACDEFGHIKLMNPQRSTVWY"},
        ),
        objectives=(ObjectiveSpec("binding_detected", "maximize"), ObjectiveSpec("kd_molar", "minimize")),
        response_spaces=(ResponseSpaceSpec("panel", "json", description="Candidate sequence and assay round"),),
        acquisition=AcquisitionSpec("fixed_order", (), "maximize", "Submit the next eligible panel candidate."),
        reservoir=ReservoirSpec(
            "fixed_panel", (ReservoirExpansionSpec("panel", "emit_candidate", "panel", True),),
            "minibinder assay v1 sequence admission", "target construct and canonical sequence",
        ),
        surrogate=SurrogateSpaceSpec("none", "Typed assay observations available for future model adapters", "none"),
        metadata={"backend": args.backend, "rounds": 6, "per_round": args.per_round},
    )


def main(argv=None):
    from tasks.minibinder.core.campaign import run

    args = parse_args(argv)
    return run(args, describe_ldm_task(args))


if __name__ == "__main__":
    raise SystemExit(main())
