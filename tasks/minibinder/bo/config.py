"""Argument registration, defaults and combination checks for the unified runner."""
import math
from pathlib import Path
from tasks.minibinder.core.schedule import Schedule
from tasks.minibinder.bo.settings import resolve, DEFAULT_BRANCH_CANDIDATES, DEFAULT_COMPUTE_BATCH, DEFAULT_SUPPORT_SIZE, DEFAULT_GROUP, DEFAULT_ORACLES, DEFAULT_HIT_KD_NM
from tasks.minibinder.protein_tools.catalog import BACKENDS
from tasks.minibinder.protein_tools.interaction import MODES, DEFAULT_MODE
from tasks.minibinder.bo.modeling.priors import DEFAULT_PRIOR_BINDING_PROBABILITY, DEFAULT_PRIOR_PKD
from tasks.minibinder.bo.search.domain import legal_lengths


def add_arguments(parser):
    parser.add_argument('--compute-score-protocol', choices=('ipsae', 'esmfold2_prodigy'), default='ipsae',
                        help='Frozen public C protocol; historical runs default to ipsae')
    bo = parser.add_argument_group("sequence BO (--method sequence_bo)")
    bo.add_argument('--bo-candidate-source', choices=('scripted', 'research'))
    bo.add_argument('--bo-batch-optimizer', choices=('portfolio', 'local_search'))
    bo.add_argument('--bo-acquisition-horizon', choices=('one_step', 'remaining_rounds'), default='remaining_rounds')
    bo.add_argument('--bo-compute-controller', choices=('policy', 'agent'))
    bo.add_argument('--research-driver', choices=('pi', 'fixture'))
    bo.add_argument('--research-candidates-per-branch', type=int)
    bo.add_argument('--research-max-turns', type=int)
    bo.add_argument('--research-wet-override-until-q', type=int, default=0,
                    help='Allow Agent wet-list replacement while valid Q count is below this threshold; 0 disables')
    parser.add_argument('--protein-design-backends', nargs='+', action='extend', default=[],
                        choices=BACKENDS)
    parser.add_argument('--protein-design-budget', type=int, default=0,
                        help='Session-wide design output attempts, separate from formal computation and wet quotas')
    parser.add_argument('--protein-design-mode', choices=MODES, default=DEFAULT_MODE,
                        help='sync waits for complete design batches; async returns request IDs (historical default)')
    bo.add_argument('--bo-rollout-support-size', type=int, default=DEFAULT_SUPPORT_SIZE)
    bo.add_argument('--bo-compute-batch-size', type=int, default=DEFAULT_COMPUTE_BATCH)
    bo.add_argument('--bo-diagnostic', choices=('one_step', 'research', 'portfolio', 'rollout', 'final_policy', 'batch_compute', 'compute_replay', 'final_policy_freeze', 'final_policy_score'))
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
    bo.add_argument("--bo-kernel", choices=("kmer", "kmer_tk", "subsequence", "protbert_rbf", "protbert_matern52", "gated_kmer_splitssk_hamming_protbert"))
    bo.add_argument('--bo-full-observed', action='store_true', help='Full observed sequence/channel variational positions and converged ELBO fitting')
    bo.add_argument('--bo-fit-timeout', type=float, default=300)
    bo.add_argument('--bo-decision-timeout', type=float, default=60)
    bo.add_argument("--bo-components", type=int, choices=(1, 2, 3), help="1 for ICM, 2 or 3 for LMC")
    bo.add_argument("--compute-policy", choices=("zero", "fixed", "adaptive"))
    bo.add_argument("--compute-acquisition", choices=("local", "mes", "pes", "mfkg", "mfmes", "one_step_hits"))
    bo.add_argument('--compute-stop-rule', choices=('agent', 'mf_ratio', 'next_batch', 'remaining_rounds', 'remaining_rounds_batch'))
    bo.add_argument('--rollout-cost-threshold', type=float)
    bo.add_argument('--rollout-utility', choices=('purified_hit_fraction', 'best_pkd'))
    bo.add_argument('--rollout-stop-sizes', type=int, nargs='+', action='extend')
    bo.add_argument('--rollout-stop-paths', type=int, nargs='+', action='extend')
    parser.add_argument("--compute-ceiling", type=int)
    bo.add_argument("--fixed-per-round", type=int)
    bo.add_argument("--information-threshold", type=float)
    bo.add_argument("--model-cache", type=Path)
    bo.add_argument("--encoder-device")
    bo.add_argument("--bo-search", choices=("sequence", "panel"))
    bo.add_argument("--bo-restarts", type=int)
    bo.add_argument("--bo-maxiter", type=int)
    bo.add_argument("--bo-fit-steps", type=int)
    bo.add_argument("--bo-entropy-samples", type=int)
    bo.add_argument("--bo-search-lengths", type=int, nargs="+", help="Retired: search uses the task's full legal length range")
    bo.add_argument("--bo-compute-workers", type=int)
    bo.add_argument("--bo-wet-group", type=int)
    bo.add_argument('--bo-final-policy', choices=('mean', 'hit_probability', 'pessimistic_hit'))
    parser.add_argument('--bo-hit-kd-nm', type=float, default=DEFAULT_HIT_KD_NM,
                        help='Run-level purified hit threshold in nM; shared by GP and Pure Agent. Explicitly set for new experiments.')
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
    bo.add_argument("--bo-prior-pkd", type=float,
                    help=f'initial quantitative latent pKd mean (default {DEFAULT_PRIOR_PKD})')
    bo.add_argument('--bo-prior-compute-mean', type=float,
                    help='C prior mean in the selected protocol units; required for ESMFold2 + PRODIGY GP runs')
    bo.add_argument('--bo-prior-binding-probability', type=float,
                    help=f'initial marginal supernatant-positive probability (default {DEFAULT_PRIOR_BINDING_PROBABILITY})')
    bo.add_argument("--bo-prior-correlation", type=float)
    return bo


def configure(parser, args, bo):
    if args.bo_search_lengths is not None:
        parser.error('--bo-search-lengths is retired: length is searched over the full task domain, not a fixed grid')
    if args.method == 'sequence_bo':
        from tasks.minibinder.bo.modeling.priors import compute_prior_mean
        try:
            compute_prior_mean(args)
        except ValueError as exc:
            parser.error(str(exc))
    if args.compute_score_protocol == 'esmfold2_prodigy' and (
            args.backend not in {'prodigy', 'wet'} or not getattr(args, 'hub_url', None)):
        parser.error('esmfold2_prodigy requires an explicit Hub with --backend prodigy or wet; synthetic scores are not pKd')
    if args.research_wet_override_until_q < 0:
        parser.error('research wet override threshold must be nonnegative')
    if args.research_wet_override_until_q and (args.method != 'sequence_bo'
            or args.bo_candidate_source != 'research' or args.bo_compute_controller != 'agent'):
        parser.error('wet override requires sequence_bo, research candidates and Agent control')
    if args.compute_ceiling is not None and args.compute_ceiling < 0:
        parser.error('compute ceiling must be nonnegative')
    if args.protein_design_budget < 0 or (args.protein_design_backends and args.protein_design_budget == 0):
        parser.error('Enabled protein design backends require a positive --protein-design-budget')
    if args.protein_design_backends and not getattr(args,'hub_url',None):
        parser.error('Protein design tools require an explicit --hub-url')
    from tasks.minibinder.bo.settings import hit_objective
    try:
        hit_objective(args.bo_hit_kd_nm)
    except ValueError as exc:
        parser.error(str(exc))
    if args.bo_diagnostic and args.method != 'sequence_bo':
        parser.error('offline rollout uses --method sequence_bo')
    if args.method == "sequence_bo":
        args.bo_candidate_source = args.bo_candidate_source or 'scripted'
        args.bo_batch_optimizer = args.bo_batch_optimizer or 'portfolio'
        args.bo_compute_controller = args.bo_compute_controller or 'policy'
        args.research_driver = args.research_driver or 'pi'
        one_step = args.bo_acquisition_horizon == 'one_step'
        if one_step:
            if args.bo_candidate_source != 'research' or args.bo_compute_controller != 'agent' or args.bo_diagnostic not in (None, 'one_step'):
                parser.error('one_step requires research candidates and Agent compute control')
            if args.compute_stop_rule not in (None, 'agent'):
                parser.error('one_step requires --compute-stop-rule=agent; no rollout/cost gate')
            if args.batch_gain_threshold_hits is not None or args.rollout_cost_threshold is not None:
                parser.error('one_step has no computation gain threshold')
            args.compute_stop_rule = 'agent'
            args.compute_acquisition = args.compute_acquisition or 'one_step_hits'
        elif args.compute_stop_rule == 'agent':
            parser.error('--compute-stop-rule=agent requires one_step')
        if args.compute_acquisition == 'one_step_hits' and not one_step:
            parser.error('one_step_hits requires --bo-acquisition-horizon=one_step')
        if args.bo_diagnostic == 'one_step' and not one_step:
            parser.error('one_step diagnostic requires one_step acquisition')
        args.research_candidates_per_branch = DEFAULT_BRANCH_CANDIDATES if args.research_candidates_per_branch is None else args.research_candidates_per_branch
        args.research_max_turns = args.research_max_turns or 4096
        args.replay_replicates = 2 if args.replay_replicates is None else args.replay_replicates
        args.bo_acquisition_optimizer = args.bo_acquisition_optimizer or 'discrete_local'
        args.batch_oracle_count = DEFAULT_ORACLES if args.batch_oracle_count is None else args.batch_oracle_count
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
        if args.bo_candidate_source == 'research':
            incompatible = tuple(k for k in incompatible if k != 'agent_profile')
            if args.research_driver == 'pi' and not args.agent_profile:
                parser.error('research Pi requires --agent-profile with public research_task inputs')
            if args.research_driver == 'fixture' and (args.backend != 'mock' or args.agent_profile):
                parser.error('fixture researcher is only for explicit mock validation, without a provider profile')
            if args.research_candidates_per_branch < 24 or args.research_max_turns < 1:
                parser.error('research needs at least 24 candidates per branch and a positive turn limit')
        elif args.bo_compute_controller == 'agent' or args.research_driver == 'fixture':
            parser.error('Agent control/fixture requires --bo-candidate-source=research')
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
                        bo_search_lengths=list(legal_lengths()), bo_compute_workers=1, bo_wet_group=DEFAULT_GROUP, compute_cost=1.,
                        bo_prior_pkd=DEFAULT_PRIOR_PKD, bo_prior_binding_probability=DEFAULT_PRIOR_BINDING_PROBABILITY,
                        bo_prior_correlation=.1, quantitative_cost=1000., bo_refit_every=8,
                        bo_mf_samples=128, bo_mf_quadrature=32, bo_mf_representers=32, mf_ratio_threshold=1.,
                        mf_uncertain_policy="midpoint", compute_stop_rule='mf_ratio',
                        rollout_cost_threshold=.01, rollout_stop_sizes=[512, 1024],
                        rollout_stop_paths=[32, 128, 512], bo_final_policy='mean',
                        bo_hit_kd_nm=DEFAULT_HIT_KD_NM, bo_pessimistic_quantile=.1)
        for key, default in defaults.items():
            if key == 'bo_fit_steps' and args.bo_full_observed:
                default = 2000
            if getattr(args, key) is None:
                setattr(args, key, default)
        if args.bo_full_observed and args.bo_fit_steps < 200:
            parser.error('full-observed fitting requires bo-fit-steps >= 200')
        if not math.isfinite(args.bo_fit_timeout) or args.bo_fit_timeout <= 0:
            parser.error('bo-fit-timeout must be positive and finite')
        if not math.isfinite(args.bo_decision_timeout) or args.bo_decision_timeout <= 0:
            parser.error('bo-decision-timeout must be positive and finite')
        if args.bo_kernel == 'gated_kmer_splitssk_hamming_protbert':
            if args.bo_acquisition_optimizer != 'discrete_local' or not args.bo_full_observed:
                parser.error('four-component kernel requires discrete_local and --bo-full-observed')
        if not one_step and (args.bo_candidate_source == 'research' or args.bo_batch_optimizer == 'local_search'):
            if (args.compute_stop_rule != 'remaining_rounds_batch' or args.bo_final_policy != 'hit_probability'
                    or args.bo_diagnostic):
                parser.error('research/whole-batch search requires batch rollout and final hit_probability')
        if one_step and (args.bo_final_policy != 'hit_probability' or args.compute_policy != 'adaptive'
                         or args.bo_compute_list_policy == 'rollout_portfolio' or args.bo_wet_policy == 'rollout_portfolio'):
            parser.error('one_step requires adaptive Agent control, final hit_probability, no rollout portfolio')
        if (not math.isfinite(args.bo_hit_kd_nm) or args.bo_hit_kd_nm <= 0
                or not 0 < args.bo_pessimistic_quantile < .5):
            parser.error('positive finite hit Kd and pessimistic quantile in (0,0.5) required')
        if args.bo_final_policy != 'mean' and args.bo_search != 'sequence':
            parser.error('final recommendation policies require sequence search')
        if args.rollout_utility == 'purified_hit_fraction':
            if args.bo_diagnostic:
                if args.bo_diagnostic not in ('research','portfolio','rollout','batch_compute','compute_replay') or args.rollout_horizons != ['remaining_rounds']:
                    parser.error('purified_hit_fraction diagnostic requires remaining_rounds only')
            elif args.compute_stop_rule != 'remaining_rounds_batch' and (args.compute_stop_rule != 'remaining_rounds' or explicit_rollout_threshold is None):
                parser.error('purified_hit_fraction requires remaining_rounds and an explicit fraction-per-cost --rollout-cost-threshold')
        if args.compute_stop_rule == 'remaining_rounds_batch':
            if (args.compute_acquisition != 'mfkg' or args.bo_acquisition_optimizer != 'discrete_local'
                    or args.rollout_utility != 'purified_hit_fraction'
                    or explicit_batch_threshold is None or not math.isfinite(explicit_batch_threshold)
                    or explicit_batch_threshold < 0 or args.batch_oracle_count < 2):
                parser.error('batch rollout requires discrete MF-KG, purified_hit_fraction, '
                             'at least two oracle paths and an explicit nonnegative --batch-gain-threshold-hits')
        if args.bo_compute_list_policy == 'rollout_portfolio' or args.bo_wet_policy == 'rollout_portfolio':
            if (args.compute_stop_rule != 'remaining_rounds_batch'
                    or args.bo_final_policy != 'hit_probability'):
                parser.error('portfolio requires batch stopping and final hit_probability')
        if args.compute_stop_rule not in ('mf_ratio', 'agent'):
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
            try:
                args.experiment_settings = resolve(args)
            except ValueError as exc:
                parser.error(str(exc))
        if (args.compute_ceiling < 0 or args.fixed_per_round < 0
                or not math.isfinite(args.information_threshold) or args.information_threshold <= 0):
            parser.error("invalid computation quota or information threshold")
        if (min(args.bo_restarts, args.bo_maxiter, args.bo_fit_steps, args.bo_entropy_samples,
                args.bo_compute_workers, args.bo_wet_group, args.bo_refit_every, args.bo_mf_samples,
                args.bo_mf_quadrature, args.bo_mf_representers) < 1
                or args.bo_search_lengths != list(legal_lengths())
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
        from tasks.minibinder.bo.modeling.covariance import ChannelCovariance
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
    elif any(getattr(args, action.dest) != action.default for action in bo._group_actions):
        parser.error("sequence BO parameters require --method sequence_bo")
    else:
        args.compute_ceiling = 100000 if args.compute_ceiling is None else args.compute_ceiling
        if args.backend == 'prodigy' and (args.llm_agent != 'pure' or not args.hub_url):
            parser.error('Pure PRODIGY runs require --llm-agent pure and --hub-url')
