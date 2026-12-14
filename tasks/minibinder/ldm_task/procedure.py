"""Shared runner entry point for the minibinder assay task."""

import argparse
import math
from pathlib import Path

from ldm_tts.contracts import (
    AcquisitionSpec, CandidateDomainSpec, LDMTaskSpec, ObjectiveSpec, ReservoirExpansionSpec,
    ReservoirSpec, ResponseSpaceSpec, SurrogateSpaceSpec,
)

from tasks.minibinder.core.schedule import Schedule


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mock", "prodigy", "dry", "wet"), default="dry")
    parser.add_argument("--campaign-id", default="minibinder-wp01")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/minibinder-wp01"))
    parser.add_argument("--hub-url", help="independent LDM Hub URL")
    parser.add_argument("--method", default="external", help="display label in LDM Hub")
    from tasks.minibinder.bo.config import add_arguments, configure
    bo = add_arguments(parser)
    parser.add_argument("--target-construct", default="mock-target-v1")
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--panel-method", help="method name under a per-round --candidates directory")
    parser.add_argument("--schedule", type=Path, help="JSON array of externally assigned assay/quota pairs")
    parser.add_argument("--model-config", type=Path, help="JSON model and kernel settings for panel selection")
    parser.add_argument("--features", type=Path, help="JSON sequence-keyed auxiliary feature sidecar")
    parser.add_argument("--fast-acquisition", choices=("kg", "positivity"), help="enable scheduled batch acquisition")
    parser.add_argument("--compute-screen-budget", type=int, help="distinct public compute scores per round on Hub")
    parser.add_argument("--compute-search-plan", type=Path, help="Harness compute batch schedule for simulated assays")
    parser.add_argument("--handoff-dir", type=Path, help="shared directory for pre-dispatch shortlist reconciliation")
    parser.add_argument("--handoff-methods", nargs=3, metavar="METHOD", help="three method labels, including --method")
    parser.add_argument("--fast-provider", help="trusted WP02 fast-compute provider factory in MODULE:FACTORY format")
    parser.add_argument("--fast-config", type=Path, help="optional JSON config passed to --fast-provider")
    parser.add_argument("--mock-agent", choices=("ldm", "pure"), help="run the scripted agent and mock simulation tools")
    parser.add_argument('--llm-agent', choices=('ldm','pure'), help='real research harness, with Hub evaluations')
    parser.add_argument('--agent-profile',type=Path,help='frozen administrator runtime profile')
    parser.add_argument("--simulation-wait-seconds", type=float,
                        help="shared simulation queue deadline, defaults to 300 s or 200 s per budgeted candidate")
    parser.add_argument("--mock-scenario", default="positive")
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
    args = parser.parse_args(argv)
    from tasks.minibinder.bo.registry import validate_online
    try:
        validate_online(args)
    except ValueError as exc:
        parser.error(str(exc))
    configure(parser, args, bo)
    if args.simulation_wait_seconds is None:
        args.simulation_wait_seconds = max(300, 200 * (args.compute_screen_budget or 0))
    if not 0 < args.simulation_wait_seconds < float("inf"):
        parser.error("--simulation-wait-seconds must be positive and finite")
    return args


def describe_ldm_task(args):
    schedule = Schedule.load(args.schedule, args.per_round, wet=args.backend == "wet")
    if args.method == "sequence_bo":
        acquisition = AcquisitionSpec("scheduled_ucb", (), "maximize",
                                      f"Wet policy {args.bo_wet_policy}; final policy {args.bo_final_policy}; external assay schedule.")
        if args.bo_candidate_source == 'research':
            acquisition = AcquisitionSpec('research_batch_rollout', (), 'maximize',
                'Main researcher controls computation; GP selects complete batches for cumulative purified hits.')
    elif args.mock_agent == "pure" or args.llm_agent == 'pure':
        acquisition = AcquisitionSpec("agent_selection", (), "maximize", "Dispatch the agent's frozen shortlist.")
    else:
        acquisition = AcquisitionSpec("fixed_order", (), "maximize", "Submit the next eligible panel candidate.")
    return LDMTaskSpec(
        task="minibinder",
        candidate_domain=CandidateDomainSpec(
            "minibinder", "amino_acid_sequence", None, "Canonical mature single-chain sequence",
            {"min_length": 40, "max_length": 100, "alphabet": "ACDEFGHIKLMNPQRSTVWY"},
        ),
        objectives=(ObjectiveSpec("binding_detected", "maximize"), ObjectiveSpec("kd_molar", "minimize")),
        response_spaces=(ResponseSpaceSpec("panel", "json", description="Candidate sequence and assay round"),),
        acquisition=acquisition,
        reservoir=ReservoirSpec(
            "research_expansion" if getattr(args, 'bo_candidate_source', None) == 'research' else "fixed_panel",
            (ReservoirExpansionSpec("panel", "emit_candidate", "panel", True),),
            "minibinder assay v1 sequence admission", "target construct and canonical sequence",
        ),
        surrogate=(SurrogateSpaceSpec("kernel", "Sequence GP with separate assay and computation channels", "implicit")
                   if args.method == "sequence_bo" else SurrogateSpaceSpec("none", "Typed assay observations", "none")),
        metadata={"backend": args.backend, "rounds": len(schedule.rounds), "per_round": args.per_round,
                  "schedule": schedule.to_json()},
    )


def main(argv=None):
    args = parse_args(argv)
    try:
        if args.bo_diagnostic:
            if args.bo_diagnostic == 'one_step':
                from tasks.minibinder.repro.diagnostics.one_step_diagnostic import run
                return run(args)
            if args.bo_diagnostic == 'research':
                from tasks.minibinder.repro.diagnostics.research_diagnostic import run
                return run(args)
            if args.bo_diagnostic == 'portfolio':
                from tasks.minibinder.repro.diagnostics.portfolio_diagnostic import run
                return run(args)
            if args.bo_diagnostic == 'compute_replay':
                from tasks.minibinder.repro.diagnostics.compute_history_replay import run
                return run(args)
            if args.bo_diagnostic == 'batch_compute':
                from tasks.minibinder.repro.diagnostics.batch_compute_diagnostic import run
                return run(args)
            if args.bo_diagnostic in ('final_policy_freeze','final_policy_score'):
                from tasks.minibinder.repro.benchmarks.final_policy_experiment import freeze, score
                return freeze(args) if args.bo_diagnostic == 'final_policy_freeze' else score(args)
            if args.bo_diagnostic == 'final_policy':
                from tasks.minibinder.repro.diagnostics.final_policy_diagnostic import run_diagnostic
                return run_diagnostic(args)
            from tasks.minibinder.repro.diagnostics.rollout_diagnostic import run_diagnostic
            return run_diagnostic(args)
        if args.method == "sequence_bo":
            from tasks.minibinder.bo.runtime.runner import run_campaign
            return run_campaign(args)
        from tasks.minibinder.core.campaign import run
        return run(args, describe_ldm_task(args))
    except BaseException as exc:
        if args.hub_url and not args.dry_run:
            import time
            from ldm_tts.hub.client import SessionStopped
            from ldm_tts.engine.run_store import atomic_json_write
            if isinstance(exc, SessionStopped):
                atomic_json_write(args.out_dir / "hub-status.json", {"state": "stopped", "updated_at": time.time()})
                return 0
            atomic_json_write(args.out_dir / "hub-status.json", {"state": "failed", "updated_at": time.time(),
                                                                "error": str(exc)})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
