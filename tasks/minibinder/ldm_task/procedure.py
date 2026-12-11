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
    bo = parser.add_argument_group("sequence BO (--method sequence_bo)")
    bo.add_argument('--bo-diagnostic', choices=('portfolio', 'rollout', 'final_policy', 'batch_compute', 'compute_replay', 'final_policy_freeze', 'final_policy_score'))
    bo.add_argument('--bo-acquisition-optimizer', choices=('discrete_local','relaxed_lbfgs'))
    bo.add_argument('--replay-compute-counts', type=int, nargs='+', action='extend')
    bo.add_argument('--replay-replicates', type=int)
    bo.add_argument('--batch-compute-until-stop', action='store_true', default=None, help='repeat C32 decisions within each scheduled assay round')
    bo.add_argument('--batch-oracle-count', type=int)
    bo.add_argument('--batch-gain-threshold-hits', type=float)
    bo.add_argument('--batch-oracle-workers', type=int)
    bo.add_argument('--bo-compute-list-policy', choices=('mfkg', 'rollout_portfolio'), default='mfkg')
    bo.add_argument('--bo-wet-policy', choices=('heuristic', 'rollout_portfolio'), default='heuristic')
    bo.add_argument('--final-policy-manifest', type=Path)
    bo.add_argument('--final-reference-root', type=Path)
    bo.add_argument('--rollout-snapshot', type=Path, action='append')
    bo.add_argument('--rollout-horizons', nargs='+', action='extend', choices=('next_batch', 'remaining_rounds'))
    bo.add_argument('--rollout-sizes', type=int, nargs='+', action='extend')
    bo.add_argument('--rollout-paths', type=int, nargs='+', action='extend')
    bo.add_argument("--bo-kernel", choices=("kmer", "kmer_tk", "subsequence", "protbert_rbf", "protbert_matern52"))
    bo.add_argument("--bo-components", type=int, choices=(1, 2, 3), help="1 for ICM, 2 or 3 for LMC")
    bo.add_argument("--compute-policy", choices=("zero", "fixed", "adaptive"))
    bo.add_argument("--compute-acquisition", choices=("local", "mes", "pes", "mfkg", "mfmes"))
    bo.add_argument('--compute-stop-rule', choices=('mf_ratio', 'next_batch', 'remaining_rounds', 'remaining_rounds_batch'))
    bo.add_argument('--rollout-cost-threshold', type=float)
    bo.add_argument('--rollout-utility', choices=('purified_hit_fraction', 'best_pkd'))
    bo.add_argument('--rollout-stop-sizes', type=int, nargs='+', action='extend')
    bo.add_argument('--rollout-stop-paths', type=int, nargs='+', action='extend')
    bo.add_argument("--compute-ceiling", type=int)
    bo.add_argument("--fixed-per-round", type=int)
    bo.add_argument("--information-threshold", type=float)
    bo.add_argument("--model-cache", type=Path)
    bo.add_argument("--encoder-device")
    bo.add_argument("--bo-search", choices=("sequence", "panel"))
    bo.add_argument("--bo-restarts", type=int)
    bo.add_argument("--bo-maxiter", type=int)
    bo.add_argument("--bo-fit-steps", type=int)
    bo.add_argument("--bo-entropy-samples", type=int)
    bo.add_argument("--bo-search-lengths", type=int, nargs="+")
    bo.add_argument("--bo-compute-workers", type=int)
    bo.add_argument("--bo-wet-group", type=int)
    bo.add_argument('--bo-final-policy', choices=('mean', 'hit_probability', 'pessimistic_hit'))
    bo.add_argument('--bo-hit-kd-nm', type=float)
    bo.add_argument('--bo-pessimistic-quantile', type=float)
    bo.add_argument("--compute-cost", type=float)
    bo.add_argument("--quantitative-cost", type=float)
    bo.add_argument("--mf-ratio-threshold", type=float, help="continue MF-KG/MF-MES when cost-adjusted gain ratio exceeds this value (default 1)")
    bo.add_argument("--mf-uncertain-policy", choices=("midpoint", "optimistic", "pessimistic"))
    bo.add_argument("--bo-prior-matrix", type=Path, help="JSON correlation matrix in evaluation channel order")
    bo.add_argument("--bo-refit-every", type=int)
    bo.add_argument("--bo-mf-samples", type=int)
    bo.add_argument("--bo-mf-quadrature", type=int)
    bo.add_argument("--bo-mf-representers", type=int)
    bo.add_argument("--bo-prior-pkd", type=float)
    bo.add_argument('--bo-prior-binding-probability', type=float,
                    help='initial marginal supernatant-positive probability (default 0.1; legacy 0.5)')
    bo.add_argument("--bo-prior-correlation", type=float)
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
    if args.bo_diagnostic and args.method != 'sequence_bo':
        parser.error('offline rollout uses --method sequence_bo')
    if args.method == "sequence_bo":
        args.replay_replicates = 2 if args.replay_replicates is None else args.replay_replicates
        args.bo_acquisition_optimizer = args.bo_acquisition_optimizer or 'discrete_local'
        args.batch_oracle_count = 100 if args.batch_oracle_count is None else args.batch_oracle_count
        explicit_batch_threshold = args.batch_gain_threshold_hits
        args.batch_gain_threshold_hits = 0. if args.batch_gain_threshold_hits is None else args.batch_gain_threshold_hits
        args.batch_oracle_workers = 1 if args.batch_oracle_workers is None else args.batch_oracle_workers
        explicit_rollout_threshold = args.rollout_cost_threshold
        args.rollout_utility = args.rollout_utility or 'best_pkd'
        if args.rollout_utility == 'purified_hit_fraction' and args.bo_final_policy is None:
            args.bo_final_policy = 'pessimistic_hit'
        args.rollout_horizons = args.rollout_horizons or (['remaining_rounds'] if args.rollout_utility == 'purified_hit_fraction' else ['next_batch', 'remaining_rounds'])
        args.rollout_sizes = args.rollout_sizes or [256, 512, 1024]
        args.rollout_paths = args.rollout_paths or [8, 32, 128]
        if args.backend not in {"mock", "prodigy"}:
            parser.error("sequence_bo requires --backend mock or prodigy")
        incompatible = ("model_config", "mock_agent", "llm_agent", "fast_acquisition", "compute_screen_budget", "compute_search_plan",
                        "dashboard_port", "fast_provider", "fast_config", "agent_profile", "handoff_dir")
        if args.bo_diagnostic:
            if args.bo_diagnostic == 'batch_compute':
                if args.hub_url or args.rollout_snapshot:
                    parser.error('batch compute starts without observations and forbids Hub/snapshots')
                if args.batch_oracle_count < 2 or args.batch_oracle_workers < 1 or args.batch_gain_threshold_hits < 0 or not math.isfinite(args.batch_gain_threshold_hits):
                    parser.error('invalid batch oracle settings')
            elif args.bo_diagnostic == 'compute_replay':
                if args.hub_url or len(args.rollout_snapshot or []) != 2:
                    parser.error('compute replay requires initial and public-history snapshots, no Hub')
                if args.replay_replicates < 2 or any(n < 0 for n in (args.replay_compute_counts or [])):
                    parser.error('invalid replay counts/replicates')
            elif args.bo_diagnostic == 'final_policy_score':
                if not args.hub_url or not args.final_policy_manifest or not args.final_reference_root:
                    parser.error('final policy scoring requires Hub, frozen manifest and evaluator reference root')
            elif args.hub_url or not args.rollout_snapshot:
                parser.error('offline rollout requires snapshots and forbids --hub-url')
            if args.bo_diagnostic in ('final_policy','final_policy_freeze') and len(args.rollout_snapshot) != 1:
                parser.error('final policy comparison requires one public snapshot')
            if len(args.rollout_paths) != 3 or any(n < 192 for n in args.rollout_sizes) or any(n < 2 for n in args.rollout_paths):
                parser.error('rollout requires >=192 sites and >=2 paths per stage')
        elif args.backend == "mock":
            incompatible += ("hub_url", "candidates", "features")
        elif not args.hub_url or not args.candidates or args.target_construct == "mock-target-v1":
            parser.error("prodigy requires --hub-url, --candidates and --target-construct")
        if any(getattr(args, key) is not None for key in incompatible):
            parser.error("incompatible sequence_bo options: " + ", ".join(k for k in incompatible if getattr(args, k) is not None))
        defaults = dict(bo_kernel="kmer_tk", bo_components=1, compute_policy="adaptive",
                        compute_acquisition="local", compute_ceiling=100_000, fixed_per_round=4,
                        information_threshold=0.025, encoder_device="cpu", bo_search="sequence",
                        bo_restarts=4, bo_maxiter=30, bo_fit_steps=80, bo_entropy_samples=512,
                        bo_search_lengths=[40, 60, 80, 100], bo_compute_workers=1, bo_wet_group=4, compute_cost=1.,
                        bo_prior_pkd=6., bo_prior_binding_probability=.1, bo_prior_correlation=.1, quantitative_cost=1000., bo_refit_every=8,
                        bo_mf_samples=128, bo_mf_quadrature=32, bo_mf_representers=32, mf_ratio_threshold=1.,
                        mf_uncertain_policy="midpoint", compute_stop_rule='mf_ratio',
                        rollout_cost_threshold=.01, rollout_stop_sizes=[512, 1024],
                        rollout_stop_paths=[32, 128, 512], bo_final_policy='mean',
                        bo_hit_kd_nm=100., bo_pessimistic_quantile=.1)
        for key, default in defaults.items():
            if getattr(args, key) is None:
                setattr(args, key, default)
        if (not math.isfinite(args.bo_hit_kd_nm) or args.bo_hit_kd_nm <= 0
                or not 0 < args.bo_pessimistic_quantile < .5):
            parser.error('positive finite hit Kd and pessimistic quantile in (0,0.5) required')
        if args.bo_final_policy != 'mean' and args.bo_search != 'sequence':
            parser.error('final recommendation policies require sequence search')
        if args.rollout_utility == 'purified_hit_fraction':
            if args.bo_diagnostic:
                if args.bo_diagnostic not in ('portfolio','rollout','batch_compute','compute_replay') or args.rollout_horizons != ['remaining_rounds']:
                    parser.error('purified_hit_fraction diagnostic requires remaining_rounds only')
            elif args.compute_stop_rule != 'remaining_rounds_batch' and (args.compute_stop_rule != 'remaining_rounds' or explicit_rollout_threshold is None):
                parser.error('purified_hit_fraction requires remaining_rounds and an explicit fraction-per-cost --rollout-cost-threshold')
        if args.compute_stop_rule == 'remaining_rounds_batch':
            if (args.compute_acquisition != 'mfkg' or args.bo_acquisition_optimizer != 'discrete_local'
                    or args.rollout_utility != 'purified_hit_fraction' or args.bo_hit_kd_nm != 100
                    or explicit_batch_threshold is None or not math.isfinite(explicit_batch_threshold)
                    or explicit_batch_threshold < 0 or args.batch_oracle_count != 100):
                parser.error('C32 rollout requires discrete MF-KG, purified_hit_fraction at 100 nM, '
                             '100 oracle paths and an explicit nonnegative --batch-gain-threshold-hits')
        if args.bo_compute_list_policy == 'rollout_portfolio' or args.bo_wet_policy == 'rollout_portfolio':
            if (args.compute_stop_rule != 'remaining_rounds_batch' or args.bo_wet_group != 4
                    or args.bo_final_policy != 'hit_probability'):
                parser.error('portfolio requires C32 stopping, mini-batches of 4 and final hit_probability')
        if args.compute_stop_rule != 'mf_ratio':
            if args.compute_acquisition not in {'mfkg', 'mfmes'} or args.bo_search != 'sequence':
                parser.error('policy rollout stopping requires mfkg/mfmes with sequence search')
            if args.compute_policy != 'adaptive':
                parser.error('policy rollout stopping requires adaptive computation')
            if (not math.isfinite(args.rollout_cost_threshold) or args.rollout_cost_threshold < 0
                    or len(args.rollout_stop_sizes) != 2 or min(args.rollout_stop_sizes) < 192
                    or args.rollout_stop_sizes[1] < args.rollout_stop_sizes[0]
                    or len(args.rollout_stop_paths) != 3 or min(args.rollout_stop_paths) < 2
                    or sorted(args.rollout_stop_paths) != args.rollout_stop_paths):
                parser.error('invalid rollout cost threshold, support sizes or sampling ladder')
            from tasks.minibinder.core.schedule import FAST, AFFINITY
            expected = ((FAST, 32),)*3 + ((AFFINITY, 32),)*3
            if tuple(Schedule.load(args.schedule, args.per_round).rounds) != expected:
                parser.error('online policy rollout requires three binary then three quantitative rounds, 32 each')
        if (args.compute_ceiling < 0 or args.fixed_per_round < 0
                or not math.isfinite(args.information_threshold) or args.information_threshold <= 0):
            parser.error("invalid computation quota or information threshold")
        if (min(args.bo_restarts, args.bo_maxiter, args.bo_fit_steps, args.bo_entropy_samples,
                args.bo_compute_workers, args.bo_wet_group, args.bo_refit_every, args.bo_mf_samples,
                args.bo_mf_quadrature, args.bo_mf_representers) < 1
                or any(n < 40 or n > 100 for n in args.bo_search_lengths)
                or not math.isfinite(args.compute_cost) or args.compute_cost <= 0
                or not math.isfinite(args.quantitative_cost) or args.quantitative_cost <= 0
                or not math.isfinite(args.mf_ratio_threshold) or args.mf_ratio_threshold <= 0
                or not math.isfinite(args.bo_prior_pkd) or not -.5 < args.bo_prior_correlation < 1
                or not math.isfinite(args.bo_prior_binding_probability) or not 0 < args.bo_prior_binding_probability < 1):
            parser.error("invalid sequence search settings")
        if args.compute_acquisition in {"mfkg", "mfmes"} and args.bo_search != "sequence":
            parser.error("mfkg/mfmes require dynamic sequence search")
        if args.bo_mf_samples < 2 or args.bo_mf_quadrature < 16:
            parser.error("MF estimates require at least 2 samples and 16 quadrature nodes")
        # Validate before constructing the Hub backend or submitting any request.
        from tasks.minibinder.core.channel_covariance import ChannelCovariance
        import torch
        try:
            matrix = torch.full((3, 3), args.bo_prior_correlation, dtype=torch.float64)
            matrix.fill_diagonal_(1)
            if args.bo_prior_matrix is not None:
                import json
                matrix = torch.tensor(json.loads(args.bo_prior_matrix.read_text(encoding="utf-8")), dtype=torch.float64)
                if matrix.shape != (3, 3):
                    raise ValueError("scheduled minibinder runner expects C/B/Q, a 3 by 3 prior")
                args.bo_prior_matrix = matrix.tolist()
            ChannelCovariance(matrix, [])
        except (ValueError, RuntimeError, OSError) as exc:
            parser.error(str(exc))
    elif args.backend == "prodigy" or any(getattr(args, action.dest) is not None for action in bo._group_actions):
        parser.error("sequence BO parameters require --method sequence_bo")
    if args.simulation_wait_seconds is None:
        args.simulation_wait_seconds = max(300, 200 * (args.compute_screen_budget or 0))
    if not 0 < args.simulation_wait_seconds < float("inf"):
        parser.error("--simulation-wait-seconds must be positive and finite")
    return args


def describe_ldm_task(args):
    schedule = Schedule.load(args.schedule, args.per_round, wet=args.backend == "wet")
    modeled = args.model_config is not None
    scheduled = args.fast_acquisition or ("kg" if args.mock_agent == "ldm" else None)
    if args.method == "sequence_bo":
        acquisition = AcquisitionSpec("scheduled_ucb", (), "maximize",
                                      "UCB for scheduled assays; posterior mean for the final quantitative batch.")
    elif scheduled:
        acquisition = AcquisitionSpec(scheduled, (), "maximize", "Select by assay and future quantitative utility.")
    elif args.mock_agent == "pure" or args.llm_agent == 'pure':
        acquisition = AcquisitionSpec("agent_selection", (), "maximize", "Dispatch the agent's frozen shortlist.")
    elif modeled:
        acquisition = AcquisitionSpec("ucb", (), "maximize", "Rank eligible sequences for the scheduled assay.")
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
            "fixed_panel", (ReservoirExpansionSpec("panel", "emit_candidate", "panel", True),),
            "minibinder assay v1 sequence admission", "target construct and canonical sequence",
        ),
        surrogate=(SurrogateSpaceSpec("kernel", "Sequence GP with separate assay and computation channels", "implicit")
                   if modeled or args.method == "sequence_bo" else SurrogateSpaceSpec("none", "Typed assay observations", "none")),
        metadata={"backend": args.backend, "rounds": len(schedule.rounds), "per_round": args.per_round,
                  "schedule": schedule.to_json()},
    )


def main(argv=None):
    args = parse_args(argv)
    try:
        if args.bo_diagnostic:
            if args.bo_diagnostic == 'portfolio':
                from tasks.minibinder.repro.portfolio_diagnostic import run
                return run(args)
            if args.bo_diagnostic == 'compute_replay':
                from tasks.minibinder.repro.compute_history_replay import run
                return run(args)
            if args.bo_diagnostic == 'batch_compute':
                from tasks.minibinder.repro.batch_compute_diagnostic import run
                return run(args)
            if args.bo_diagnostic in ('final_policy_freeze','final_policy_score'):
                from tasks.minibinder.repro.final_policy_experiment import freeze, score
                return freeze(args) if args.bo_diagnostic == 'final_policy_freeze' else score(args)
            if args.bo_diagnostic == 'final_policy':
                from tasks.minibinder.repro.final_policy_diagnostic import run_diagnostic
                return run_diagnostic(args)
            from tasks.minibinder.repro.rollout_diagnostic import run_diagnostic
            return run_diagnostic(args)
        if args.method == "sequence_bo":
            from tasks.minibinder.core.sequence_bo import run_campaign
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
