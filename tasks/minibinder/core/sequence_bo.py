"""One scheduled sequence BO policy loop with a selectable feedback provider."""

from copy import deepcopy
import json
import math
import time
from threading import Event, Thread

import torch

from .models import measurement_datum
from .schedule import AFFINITY, FAST, Schedule
from .priors import sequence_prior_metadata
from ..repro.synthetic_mf.kernel_comparison import build_kernel, encoder, embed
from ..repro.synthetic_mf.numeric_gate_benchmark import decision
from ..repro.synthetic_mf.numeric_information import Information
from ..repro.synthetic_mf.numeric_information_gp import BINARY, COMPUTE, DTYPE, TARGET, fit, inputs
from ..repro.synthetic_mf.world import MockOracle, random_families


def run(args, schedule, rows, oracle, features=None):
    seed, policy = args.seed, args.compute_policy
    ceiling, threshold = args.compute_ceiling, args.information_threshold
    vectors = None
    if args.bo_kernel.startswith("protbert_"):
        vectors = embed([r.sequence for r in rows], *encoder(args.model_cache, args.encoder_device), 8)
    kernel = build_kernel(args.bo_kernel, rows, vectors, features=features)
    kernels = [kernel]
    for q in range(1, args.bo_components):
        other = deepcopy(kernel)
        if other.metric is None:
            other.table = other.table.pow(2 ** q)
        else:
            other.metric.lengthscale = other.metric.lengthscale.detach() / (2 ** q)
        kernels.append(other)
    families = {}
    for i, row in enumerate(rows):
        if row.round == 1:
            feature = (features or {}).get(row.sequence)
            family = feature.scaffold_id if feature else row.family
            families.setdefault(family or row.sequence, i)
            if len(families) == 12:
                break
    inducing = torch.tensor(list(families.values()), dtype=DTYPE)
    history, rounds = [], []
    calls = 0
    for number, (assay, quota) in enumerate(schedule.rounds, 1):
        if hasattr(oracle, "begin_round"):
            oracle.begin_round(number)
        ids = [i for i, row in enumerate(rows) if row.round == number]
        sites = torch.tensor(ids, dtype=DTYPE)
        torch.manual_seed(seed)
        gp = fit(history, len(kernels), 80, base_kernels=deepcopy(kernels), inducing_sites=inducing)
        attempted, returned = [], []
        strategy = args.compute_acquisition
        best_gain = None
        remaining = list(ids)
        while True:
            if policy == "zero" or (policy == "fixed" and len(attempted) == args.fixed_per_round):
                reason = "control_allocation"
                break
            if calls >= ceiling or not remaining:
                reason = "compute_ceiling" if calls >= ceiling else "round_panel_exhausted"
                break
            with torch.no_grad():
                acq = Information(gp, strategy, seed * 100 + number, returned, target_sites=sites, samples=512)
                queries = torch.tensor(remaining, dtype=DTYPE)[:, None, None]
                gains = torch.cat([acq(chunk) for chunk in queries.split(8)])
                if not torch.isfinite(gains).all():
                    raise ArithmeticError("nonfinite information estimate")
                idx = int(gains.argmax())
                best_gain = gains[idx].item()
            if policy != "fixed" and decision(best_gain, 1, threshold, calls, ceiling) != "submit":
                reason = "below_information_threshold"
                break
            i = remaining.pop(idx)
            score = oracle.compute(rows[i].sequence)
            calls += 1
            attempted.append({"id": rows[i].candidate_id, "gain": best_gain, "score": score})
            if score is not None:
                returned.append((i, score))
                history.append([i, COMPUTE, score, -math.inf, math.inf])
        channel = BINARY if assay == FAST else TARGET
        with torch.no_grad():
            posterior = Information(gp, "local", seed, returned)
            mu, cov = posterior.joint(inputs(sites, channel))
            priority = mu if number == len(schedule.rounds) and channel == TARGET else mu + cov.diagonal().clamp_min(0).sqrt()
            chosen = sites[priority.argsort(descending=True, stable=True)[:quota]].long().tolist()
        wet = []
        sequences = [rows[i].sequence for i in chosen]
        results = (oracle.measurements(sequences, assay) if hasattr(oracle, "measurements") else
                   [oracle.measurement(seq, assay) for seq in sequences])
        for i, result in zip(chosen, results, strict=True):
            row = rows[i]
            if result is not None:
                obs = measurement_datum(row.sequence, assay, result)
                history.append([i, channel, obs.value if obs.value is not None else math.nan, obs.lower, obs.upper])
            wet.append({"id": row.candidate_id, "measurement": result})
        rounds.append({"round": number, "assay": assay, "calls": attempted, "wet": wet, "stop": reason,
                       "last_max_gain": best_gain, "correlations": gp.correlations()})
    # Grade archived choices only after the six decisions have finished.
    selected_ids = {w["id"] for r in rounds if r["assay"] == AFFINITY for w in r["wet"]}
    references = ([oracle.reference(row.sequence) for row in rows if row.candidate_id in selected_ids]
                  if isinstance(oracle, MockOracle) else None)
    return {"seed": seed, "policy": policy, "compute_attempts": calls,
            "hidden_hits_pkd_ge_7": sum(v >= 7 for v in references) if references is not None else None,
            "best_hidden_pkd": max(references or (), default=None), "rounds": rounds}


def run_campaign(args):
    schedule = Schedule.load(args.schedule, args.per_round)
    synthetic = args.backend == "mock"
    if synthetic and args.bo_search == "panel" and max(quota for _, quota in schedule.rounds) > 64:
        raise ValueError("mock sequence panels contain 64 candidates per round")
    settings = {"kernel": args.bo_kernel, "model": "ICM" if args.bo_components == 1 else "LMC",
                "components": args.bo_components, "compute_policy": args.compute_policy,
                "compute_acquisition": args.compute_acquisition, "fixed_per_round": args.fixed_per_round,
                "ceiling": args.compute_ceiling, "threshold": args.information_threshold,
                "backend": args.backend, "proxy_source": "synthetic" if synthetic else "Hub ipSAE",
                "assay_source": "synthetic" if synthetic else "Hub hidden PRODIGY, simulated assay",
                "target": args.target_construct, "seed": args.seed, "schedule": schedule.to_json(),
                "campaign": args.campaign_id, "search": args.bo_search,
                "search_restarts": args.bo_restarts, "search_iterations": args.bo_maxiter,
                "search_lengths": args.bo_search_lengths, "fit_steps": args.bo_fit_steps,
                "compute_workers": args.bo_compute_workers, "wet_group": args.bo_wet_group,
                "compute_cost": args.compute_cost, "entropy_samples": args.bo_entropy_samples}
    settings.update(prior_pkd=args.bo_prior_pkd, prior_correlation=args.bo_prior_correlation,
                    **sequence_prior_metadata(args),
                    prior_matrix=args.bo_prior_matrix, mf_uncertain_policy=args.mf_uncertain_policy,
                    covariance_version="separated-schur-v2", decision_version="paired-refinement-fallback-v2",
                    compute_cost_unit="normalized cost per public calculation")
    settings.update(quantitative_cost=args.quantitative_cost, cost_ratio=args.quantitative_cost/args.compute_cost,
                    refit_every=args.bo_refit_every, mf_samples=args.bo_mf_samples,
                    mf_quadrature=args.bo_mf_quadrature, mf_representers=args.bo_mf_representers)
    settings.update(compute_stop_rule=args.compute_stop_rule,
                    final_policy=args.bo_final_policy, hit_kd_nm=args.bo_hit_kd_nm,
                    pessimistic_quantile=args.bo_pessimistic_quantile,
                    rollout_cost_threshold=args.rollout_cost_threshold,
                    rollout_stop_sizes=args.rollout_stop_sizes, rollout_stop_paths=args.rollout_stop_paths)
    settings.update(rollout_utility=args.rollout_utility,rollout_denominator=96,
                    rollout_utility_version=('purified-three-round-hits-v1' if args.rollout_utility=='purified_hit_fraction'
                                             else 'best-latent-all-future-assays-v1'))
    if args.compute_acquisition in {"mfkg", "mfmes"}:
        settings.update(threshold=args.mf_ratio_threshold, threshold_kind="cost_adjusted_gain_ratio",
                        information_threshold_unused=True, quantitative_noise_sd=.2,
                        quantitative_pkd_bounds=[5.5,8.5])
    if args.compute_stop_rule != 'mf_ratio':
        settings.update(threshold=args.rollout_cost_threshold, threshold_kind=(
                        'purified_hit_fraction_per_compute_cost' if args.rollout_utility == 'purified_hit_fraction' else 'pKd_per_compute_cost'),
                        decision_version='paired-policy-cost-v1', decision_policy='midpoint',
                        future_compute_in_rollout=0, refit_within_rollout=False)
    if args.compute_stop_rule == 'remaining_rounds_batch':
        settings.update(threshold=args.batch_gain_threshold_hits,
                        threshold_kind='additional_purified_hits_per_C32',
                        decision_version='online-c32-purified-hits-v1',
                        oracle_paths=args.batch_oracle_count, support_size=512,
                        estimator_timeout_s=60, batch_size=32,
                        acquisition_optimizer=args.bo_acquisition_optimizer,
                        refit_every=32, refit_initialization='deterministic cumulative cold refit')
        if args.bo_compute_list_policy == 'rollout_portfolio' or args.bo_wet_policy == 'rollout_portfolio':
            settings.update(decision_version='cbq-portfolio-hits-v1',
                            compute_list_policy=args.bo_compute_list_policy, wet_policy=args.bo_wet_policy,
                            independent_confirmation_paths=100, continuation='legacy fixed wet policy; no future C')
    if synthetic:
        settings.update(mock_world=args.mock_scenario, candidates_per_round=64)
    print(json.dumps(settings), flush=True)
    if args.dry_run:
        return 0
    from ldm_tts.engine.run_store import atomic_json_write
    features = None
    if synthetic:
        rows = random_families(args.seed, 64, rounds=len(schedule.rounds))
        oracle = MockOracle(args.seed, args.mock_scenario)
        from .features import SequenceFeatures
        features = {r.sequence: SequenceFeatures(scaffold_id=r.family, alignment=r.sequence) for r in rows}
    else:
        from .bo_feedback import StructureFeedback
        oracle = StructureFeedback(args, schedule)
        rows, features = sorted(oracle.rows, key=lambda row: row.round), oracle.features
        settings.update(candidates_per_round=[sum(r.round == n for r in rows) for n in range(1, len(schedule.rounds)+1)],
                        aligned_sequences=sum(bool(f.alignment) for f in features.values()),
                        structure_protocol=oracle.routes["compute.score"]["config"]["fingerprint"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    from .bo_events import EventLog
    args.bo_event_log = EventLog(args.out_dir / "bo-events.jsonl")
    config_path = args.out_dir / 'sequence-bo-config.json'
    if config_path.exists():
        if (args.compute_stop_rule != 'remaining_rounds_batch'
                or json.loads(config_path.read_text(encoding='utf-8')) != settings):
            raise ValueError('existing run configuration differs; use a new session directory')
    else:
        atomic_json_write(config_path, settings)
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
        if args.bo_search == "sequence":
            if args.compute_stop_rule == 'remaining_rounds_batch':
                from .batch_sequence_bo import run as search_run
            else:
                from .adaptive_sequence_bo import run as search_run
            record = search_run(args, schedule, rows, oracle, features)
        else:
            record = run(args, schedule, rows, oracle, features)
        args.bo_status["state"] = "completed"
    except BaseException as exc:
        from ldm_tts.hub.client import SessionStopped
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
