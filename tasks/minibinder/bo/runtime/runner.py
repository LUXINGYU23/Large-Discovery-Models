"""One scheduled sequence BO policy loop with a selectable feedback provider."""

import json
import time
from threading import Event, Thread

import torch

from tasks.minibinder.core.schedule import Schedule, AFFINITY
from tasks.minibinder.bo.modeling.priors import sequence_prior_metadata
from tasks.minibinder.bo.settings import resolve
from tasks.minibinder.bo.search.domain import metadata as search_domain_metadata
from tasks.minibinder.simulation.world import MockOracle, random_families




def run_campaign(args):
    from tasks.minibinder.bo.modeling.encoder_resources import configure
    configure(args)
    from tasks.minibinder.bo.registry import validate_online
    validate_online(args)
    if args.bo_candidate_source == 'research' and not args.dry_run:
        from tasks.minibinder.session_adapter import initialize
        initialize(args, 'minibinder_research')
    schedule = Schedule.load(args.schedule, args.per_round)
    contract = resolve(args, schedule)
    synthetic = args.backend == "mock"
    settings = {"kernel": args.bo_kernel, "model": "ICM" if args.bo_components == 1 else "LMC",
                "components": args.bo_components, "compute_policy": args.compute_policy,
                "compute_acquisition": args.compute_acquisition, "fixed_per_round": args.fixed_per_round,
                "ceiling": args.compute_ceiling, "threshold": args.information_threshold,
                "backend": args.backend, "proxy_source": "synthetic" if synthetic else "Hub ipSAE",
                "assay_source": "synthetic" if synthetic else (
                    "CRO manual feedback" if args.backend == 'wet' else "Hub hidden PRODIGY, simulated assay"),
                "target": args.target_construct, "seed": args.seed, "schedule": schedule.to_json(),
                "campaign": args.campaign_id, "search": args.bo_search,
                "search_restarts": args.bo_restarts, "search_iterations": args.bo_maxiter,
                "sequence_search_domain": search_domain_metadata(), "fit_steps": args.bo_fit_steps,
                "compute_workers": args.bo_compute_workers, "wet_group": args.bo_wet_group,
                "compute_cost": args.compute_cost, "entropy_samples": args.bo_entropy_samples}
    settings.update(protein_design_backends=getattr(args, 'protein_design_backends', []),
                    encoder_device=args.encoder_device,
                    decision_runtime_version='hub-encoder-streamed-baseline-v1',
                    protein_design_budget=getattr(args, 'protein_design_budget', 0),
                    prior_pkd=args.bo_prior_pkd, prior_correlation=args.bo_prior_correlation,
                    **sequence_prior_metadata(args),
                    prior_matrix=args.bo_prior_matrix, mf_uncertain_policy=args.mf_uncertain_policy,
                    covariance_version="separated-schur-v2", decision_version="paired-refinement-fallback-v2",
                    compute_cost_unit="normalized cost per public calculation")
    if getattr(args,'bo_full_observed',False):
        settings.update(variational_positions='all_observed_sequence_channel_pairs',
                        fit_optimizer='Adam', fit_learning_rate=.03, fit_min_steps=200,fit_max_steps=args.bo_fit_steps,
                        fit_timeout_s=args.bo_fit_timeout,fit_convergence_rtol=1e-5,
                        fit_check_every=50,fit_patience=3,compute_noise_sd=.2,quantitative_noise_sd=.2,
                        representation_version='dynamic-gated-four-v1',research_wet_override_until_q=0)
    from tasks.minibinder.compute_protocol import protocol, AFFINITY as COMPUTE_AFFINITY, PROTOCOLS
    if protocol(args) == COMPUTE_AFFINITY:
        settings.update(compute_score_protocol=COMPUTE_AFFINITY, compute_unit='pKd',
                        compute_protocol_version=PROTOCOLS[COMPUTE_AFFINITY]['version'],
                        proxy_source='Hub ESMFold2 + PRODIGY pKd')
    if args.bo_candidate_source != 'scripted' or args.bo_batch_optimizer != 'portfolio':
        settings.update(candidate_source=args.bo_candidate_source, batch_optimizer=args.bo_batch_optimizer,
                        compute_controller=args.bo_compute_controller)
    if args.bo_candidate_source == 'research':
        from ldm_tts.harness import file_sha256
        from tasks.minibinder.bo.runtime.research import VERSION as research_version
        settings.update(research_driver=args.research_driver, candidates_per_branch=args.research_candidates_per_branch,
                        research_max_turns=args.research_max_turns,
                        agent_profile_sha256=file_sha256(args.agent_profile) if args.agent_profile else None,
                        research_version=research_version)
    settings.update(quantitative_cost=args.quantitative_cost, cost_ratio=args.quantitative_cost/args.compute_cost,
                    refit_every=args.bo_refit_every, mf_samples=args.bo_mf_samples,
                    mf_quadrature=args.bo_mf_quadrature, mf_representers=args.bo_mf_representers)
    settings.update(compute_stop_rule=args.compute_stop_rule,
                    final_policy=args.bo_final_policy, hit_kd_nm=args.bo_hit_kd_nm,
                    pessimistic_quantile=args.bo_pessimistic_quantile,
                    rollout_cost_threshold=args.rollout_cost_threshold,
                    rollout_stop_sizes=args.rollout_stop_sizes, rollout_stop_paths=args.rollout_stop_paths)
    settings.update(rollout_utility=args.rollout_utility,rollout_denominator=sum(n for a,n in schedule.rounds if a == AFFINITY),
                    rollout_utility_version=('purified-three-round-hits-v1' if args.rollout_utility=='purified_hit_fraction'
                                             else 'best-latent-all-future-assays-v1'))
    if args.compute_acquisition in {"mfkg", "mfmes"}:
        settings.update(threshold=args.mf_ratio_threshold, threshold_kind="cost_adjusted_gain_ratio",
                        information_threshold_unused=True, quantitative_noise_sd=.2,
                        quantitative_pkd_bounds=[5.5,8.5])
    if args.compute_stop_rule not in ('mf_ratio', 'agent'):
        settings.update(threshold=args.rollout_cost_threshold, threshold_kind=(
                        'purified_hit_fraction_per_compute_cost' if args.rollout_utility == 'purified_hit_fraction' else 'pKd_per_compute_cost'),
                        decision_version='paired-policy-cost-v1', decision_policy='midpoint',
                        future_compute_in_rollout=0, refit_within_rollout=False)
    if args.compute_stop_rule == 'remaining_rounds_batch':
        settings.update(threshold=args.batch_gain_threshold_hits,
                        threshold_kind='additional_purified_hits_per_compute_batch',
                        decision_version='online-c32-purified-hits-v1',
                        oracle_paths=args.batch_oracle_count, support_size=contract.pool_size if args.bo_candidate_source == 'research' else contract.support_size,
                        estimator_timeout_s=getattr(args,'bo_decision_timeout',60), batch_size=contract.compute_batch,
                        acquisition_optimizer=args.bo_acquisition_optimizer,
                        refit_every=contract.compute_batch, refit_initialization='deterministic cumulative cold refit')
        if args.bo_compute_list_policy == 'rollout_portfolio' or args.bo_wet_policy == 'rollout_portfolio':
            settings.update(decision_version='cbq-portfolio-hits-v1',
                            compute_list_policy=args.bo_compute_list_policy, wet_policy=args.bo_wet_policy,
                            independent_confirmation_paths=args.batch_oracle_count, continuation='legacy fixed wet policy; no future C')
    if synthetic:
        settings.update(mock_world=args.mock_scenario, candidates_per_round=64)
    if args.bo_candidate_source == 'research':
        settings.update(decision_version=research_version,
                        compute_threshold_role='advisory' if args.bo_compute_controller == 'agent' else 'gate',
                        screening_paths=16, independent_confirmation_paths=args.batch_oracle_count,
                        actual_evaluator_source=settings['assay_source'])
        if contract.wet_override_until_q:
            settings['research_wet_override_until_q'] = contract.wet_override_until_q
    if getattr(args, 'bo_acquisition_horizon', 'remaining_rounds') == 'one_step':
        settings.update(acquisition_horizon='one_step', decision_version='one-step-quantitative-recommendation-hits-v1',
                        compute_threshold_role='none', threshold=None, threshold_kind='none',
                        compute_acquisition='one_step_recommendation_hits',
                        wet_policy='B one-step recommendation hits; Q4-5 UCB; Q6 hit_probability',
                        utility='expected hits in one quantitative recommendation',
                        rollout_utility=None, rollout_denominator=None, rollout_utility_version=None,
                        future_rounds_simulated=0, estimator_timeout_s=60)
    print(json.dumps(settings), flush=True)
    if args.dry_run:
        return 0
    from ldm_tts.engine.run_store import atomic_json_write
    features = None
    if synthetic:
        rows = random_families(args.seed, 64, rounds=len(schedule.rounds))
        oracle = MockOracle(args.seed, args.mock_scenario)
        if args.bo_candidate_source == 'research' or args.compute_stop_rule == 'remaining_rounds_batch':
            from tasks.minibinder.simulation.research import DurableMockFeedback
            oracle = DurableMockFeedback(oracle, args.out_dir)
        from tasks.minibinder.bo.modeling.features import SequenceFeatures
        features = {r.sequence: SequenceFeatures(scaffold_id=r.family, alignment=r.sequence) for r in rows}
    else:
        from tasks.minibinder.bo.runtime.feedback import StructureFeedback
        oracle = StructureFeedback(args, schedule)
        rows, features = sorted(oracle.rows, key=lambda row: row.round), oracle.features
        settings.update(candidates_per_round=[sum(r.round == n for r in rows) for n in range(1, len(schedule.rounds)+1)],
                        aligned_sequences=sum(bool(f.alignment) for f in features.values()),
                        structure_protocol=oracle.routes["compute.score"]["config"]["fingerprint"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    from tasks.minibinder.bo.modeling.kernel_audit import kernel_spec
    settings['kernel_specification'] = kernel_spec(
        args.bo_kernel, features, args.bo_components, getattr(args, 'features', None))
    from tasks.minibinder.bo.runtime.events import EventLog
    args.bo_event_log = EventLog(args.out_dir / "bo-events.jsonl")
    config_path = args.out_dir / 'sequence-bo-config.json'
    if config_path.exists():
        saved_settings = json.loads(config_path.read_text(encoding='utf-8'))
        compared_settings = dict(settings)
        if 'kernel_specification' not in saved_settings:
            # Legacy runs keep their original immutable config. Record this
            # retrospective startup description separately, without claiming
            # that it was recorded at the historical launch.
            compared_settings.pop('kernel_specification')
        if (args.compute_stop_rule not in ('remaining_rounds_batch', 'agent')
                or saved_settings != compared_settings):
            raise ValueError('existing run configuration differs; use a new session directory')
    else:
        atomic_json_write(config_path, settings)
    args.bo_event_log('kernel_startup', specification=settings['kernel_specification'],
                      original_config_has_specification='kernel_specification' in json.loads(config_path.read_text(encoding='utf-8')))
    torch.set_num_threads(1)
    if not synthetic:
        oracle.register(settings, schedule)
    args.bo_status = {"state": "running", "method": "sequence_bo", "ingested_ids": []}
    done = Event()

    def heartbeat():
        while not done.is_set():
            atomic_json_write(args.out_dir / "hub-status.json", {**args.bo_status, "updated_at": time.time()})
            done.wait(2)

    monitor = Thread(target=heartbeat, daemon=True)
    monitor.start()
    try:
        if args.bo_candidate_source == 'research':
            from tasks.minibinder.bo.runtime.research import run as search_run
        elif args.compute_stop_rule == 'remaining_rounds_batch':
            from tasks.minibinder.bo.runtime.batch import run as search_run
        else:
            from tasks.minibinder.bo.runtime.adaptive import run as search_run
        record = search_run(args, schedule, rows, oracle, features)
        args.bo_status["state"] = "completed"
    except BaseException as exc:
        from ldm_tts.hub.client import SessionStopped
        from tasks.minibinder.research.harness import ResearchNeedsRecovery
        if isinstance(exc, ResearchNeedsRecovery):
            args.bo_status.update(state='needs_recovery', error=str(exc))
            args.bo_event_log('research_needs_recovery', reason=str(exc))
            return 0
        args.bo_status.update(state="stopped" if isinstance(exc, SessionStopped) else "failed", error=str(exc))
        args.bo_event_log("session_ended",state=args.bo_status['state'],error=str(exc))
        raise
    finally:
        done.set()
        monitor.join()
        atomic_json_write(args.out_dir / "hub-status.json", {**args.bo_status, "updated_at": time.time()})
        if not synthetic:
            atomic_json_write(args.out_dir / "hub-readouts.json", oracle.receipts)
    atomic_json_write(args.out_dir / "sequence-bo-result.json", {**settings, **record})
    return 0
