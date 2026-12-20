from tasks.minibinder.bo.settings import resolve
"""Scheduled assays with online, decoded sequence-space information search."""

from concurrent.futures import ThreadPoolExecutor
import math
import time

import torch
import numpy as np
from tasks.minibinder.bo.search.domain import random_sequences

from ldm_tts.engine.run_store import atomic_json_write
from tasks.minibinder.bo.modeling.observations import assay_history_row
from tasks.minibinder.core.schedule import FAST
from tasks.minibinder.bo.modeling.representations import SequenceRepresentation, SequenceCovariance, ALPHABET
from tasks.minibinder.bo.search.acquisition import WetAcquisition
from tasks.minibinder.bo.policies.multi_fidelity import MultiFidelityValue, refine_comparison, DECISION_VERSION
from tasks.minibinder.bo.modeling.covariance import COVARIANCE_VERSION
from tasks.minibinder.bo.modeling.priors import sequence_prior_means
from tasks.minibinder.bo.modeling.posterior import GaussianPosterior
from tasks.minibinder.bo.modeling.gp import BINARY, COMPUTE, TARGET, fit




def run(args, schedule, initial, oracle, features=None):
    # Rollout decisions can take longer than a structure evaluation. Dispatch an
    # accepted root immediately while evaluating the next pending-aware gate.
    # Keep completions frozen until the group is collected/refitted.
    with ThreadPoolExecutor(max_workers=args.bo_compute_workers) as dispatch:
        return _run(args, schedule, initial, oracle, features, dispatch)


def _run(args, schedule, initial, oracle, features, dispatch):
    from functools import partial
    from tasks.minibinder.bo.search.sequences import search as sequence_search
    search = partial(sequence_search, optimizer=getattr(args, 'bo_acquisition_optimizer', 'discrete_local'))
    if args.compute_acquisition not in {"mfkg", "mfmes"} or args.compute_stop_rule != "mf_ratio":
        raise ValueError("retired online method; use MF-KG/MF-MES or the C32 runtime")
    representation = SequenceRepresentation(args.bo_kernel, features, args.model_cache, args.encoder_device)
    sequences = list(dict.fromkeys(row.sequence for row in initial if row.round == 1))
    if not sequences:
        raise ValueError("initial sequences are required")
    for seq in sequences:
        representation.hard(seq)
    history, rounds, attempted_sequences = [], [], set()
    wet_seen = {}
    steps = 0
    mf = args.compute_acquisition in {"mfkg", "mfmes"}
    stop_rule = getattr(args, 'compute_stop_rule', 'mf_ratio')
    emit = getattr(args, "bo_event_log", lambda *a, **k: None)
    model_version = 0
    gp = None

    def index(sequence):
        if sequence not in sequences:
            sequences.append(sequence)
        return sequences.index(sequence)

    def persist(current):
        atomic_json_write(args.out_dir / "sequence-bo-progress.json", {
            "completed_rounds": rounds, "current": current, "history": history,
            "sequences": sequences, "compute_attempts": len(attempted_sequences),
            "target_value_scale": "absolute_pKd",
            "covariance_version": COVARIANCE_VERSION,
            "decision_version": DECISION_VERSION if stop_rule == 'mf_ratio' else 'paired-policy-cost-v1',
            "compute_stop_rule": stop_rule,
            "search": "discrete_local", "features": {
                seq: {"scaffold_id": f.scaffold_id, "alignment": f.alignment}
                for seq, f in representation.features.items()},
        })
        if hasattr(args, "bo_status"):
            args.bo_status.update(round=current["round"] if current else len(rounds),
                                  compute_attempts=len(attempted_sequences),
                                  ingested_ids=[r["id"] for r in getattr(oracle, "receipts", [])])

    def refit_model(number):
        nonlocal gp, model_version
        started = time.monotonic()
        vectors = torch.stack([representation.hard(seq) for seq in sequences])
        torch.manual_seed(args.seed + number)
        kernels = [SequenceCovariance(representation, 2 ** q) for q in range(args.bo_components)]
        if kernels[0].metric is not None and len(vectors) > 1:
            scale = torch.pdist(vectors[:64, :representation.dimension]).median().clamp_min(1e-5)
            for kernel in kernels:
                kernel.metric.lengthscale = scale
        # Inducing sequences are selected without outcomes; channel locations are fixed during fitting.
        selected = torch.linspace(0, len(vectors) - 1, min(12, len(vectors))).long()
        previous = gp
        gp = fit(history, args.bo_components, args.bo_fit_steps, initial_corr=args.bo_prior_correlation,
                 base_kernels=kernels, inducing_sites=vectors[selected], input_values=vectors,
                 channel_means=sequence_prior_means(args), development_gp=previous if mf else None,
                 target_sd=.2 if mf else .25, prior_matrix=getattr(args, "bo_prior_matrix", None))
        model_version += 1
        from tasks.minibinder.bo.modeling.kernel_audit import fit_kernel_audit
        emit("refit", round=number, model_version=model_version, elapsed_s=time.monotonic()-started,
             kernel=fit_kernel_audit(representation, sequences, history, args.bo_components, vectors),
             training_counts={str(c):sum(r[1]==c for r in history) for c in range(3)},
             correlations=gp.correlations(), covariance=gp.covariance_diagnostics(),
             compute_attempts=len(attempted_sequences))

    for number, (assay, quota) in enumerate(schedule.rounds, 1):
        if hasattr(oracle, "begin_round"):
            oracle.begin_round(number)
        refit_model(number)
        observed, calls = [], []
        current = {"round": number, "assay": assay, "calls": calls, "wet": [],
                   "correlations": gp.correlations(), "training_count": len(history)}
        persist(current)

        def information(strategy="local", pending=()):
            return GaussianPosterior(gp, [*observed, *pending], vector_inputs=True)

        def mf_search(pending, blocked, refinement=0):
            started = time.monotonic()
            posterior = information("local", pending)
            seed = args.seed*10000 + steps + refinement*100003
            extra = random_sequences(np.random.default_rng(seed), 8+4*refinement)
            restarts = args.bo_restarts*(refinement+1)
            promising, _ = search(WetAcquisition(posterior,TARGET,final=True), representation,
                [*sequences, *extra], seed=seed, restarts=restarts, maxiter=args.bo_maxiter,
                lengths=args.bo_search_lengths)
            limit=args.bo_mf_representers*(refinement+1)
            # Keep mean optimizers plus diverse/new support for the maximum distribution.
            diverse=list(dict.fromkeys(extra+sequences))
            positions=torch.linspace(0,len(diverse)-1,min(len(diverse),limit//2)).long().tolist()
            refs=list(dict.fromkeys([s for s,_ in promising[:limit//2]]+[diverse[i] for i in positions]))
            sites=torch.stack([representation.hard(s) for s in refs])
            rankings=[];diagnostics=[]
            for channel in (COMPUTE,TARGET):
                acq=MultiFidelityValue(posterior,args.compute_acquisition,channel,sites,seed=seed,
                    samples=args.bo_mf_samples,integration=args.bo_mf_quadrature)
                ranking,diag=search(acq,representation,[*sequences,*extra],seed=seed,
                    restarts=restarts,maxiter=args.bo_maxiter,blocked=blocked if channel==COMPUTE else (),
                    lengths=args.bo_search_lengths)
                rankings.append(ranking);diagnostics.append(diag)
            vectors=[representation.hard(r[0][0])[None,None,:] for r in rankings]
            def precision_event(value):
                emit("precision_refinement",round=number,model_version=model_version,
                     search_refinement=refinement, compute_sequence=rankings[0][0][0],
                     reference_sequence=rankings[1][0][0],representer_sequences=refs,
                     pending_count=len(pending),**value)
            decision=refine_comparison(posterior,args.compute_acquisition,sites,*vectors,seed=seed,
                samples=args.bo_mf_samples,integration=args.bo_mf_quadrature,
                policy=args.mf_uncertain_policy, compute_cost=args.compute_cost,
                target_cost=args.quantitative_cost,ratio_threshold=args.mf_ratio_threshold,
                on_estimate=precision_event)
            emit("decision",round=number,strategy=args.compute_acquisition,model_version=model_version,
                 compute_attempts=len(attempted_sequences),pending_count=len(pending),
                 training_counts={str(c):sum(r[1]==c for r in history) for c in range(3)},
                 conditioned_since_refit=len(observed),correlations=gp.correlations(),
                 compute_sequence=rankings[0][0][0],reference_sequence=rankings[1][0][0],
                 reference_is_hypothetical=True,refinement=refinement,representer_count=len(refs),
                 elapsed_s=time.monotonic()-started,search_diagnostics=diagnostics,**decision)
            return rankings[0][0][0],decision

        reason = None
        while True:
            if args.compute_policy == "zero":
                reason = "zero_compute_control"
                break
            remaining = args.compute_ceiling - len(attempted_sequences)
            if args.compute_policy == "fixed":
                remaining = min(remaining, args.fixed_per_round - len(calls))
            if remaining <= 0:
                reason = "compute_ceiling" if len(attempted_sequences) >= args.compute_ceiling else "fixed_allocation"
                break
            pending, batch, futures = [], [], []
            slots = min(remaining,args.bo_compute_workers)
            if mf:
                slots=min(slots,args.bo_refit_every-len(observed))
            for _ in range(slots):
                steps += 1
                blocked_compute=attempted_sequences | {s for s,_ in batch}
                if mf:
                    sequence,decision=mf_search(pending,blocked_compute)
                    if decision['decision']!='compute':
                        sequence,decision=mf_search(pending,blocked_compute,refinement=1)
                    current['last_search']=decision
                    persist(current)
                    if decision['decision']!='compute' and args.compute_policy=='adaptive':
                        reason=decision['decision'];break
                    gain=decision['compute_gain']
                batch.append((sequence, gain))
                pending.append((representation.hard(sequence), None))
            if not batch:
                break
            current["pending_compute"] = [s for s, _ in batch]
            if stop_rule == 'mf_ratio':
                emit('compute_dispatch', round=number, stop_rule=stop_rule,
                     sequences=[s for s, _ in batch], gains=[g for _, g in batch],
                     compute_attempts=len(attempted_sequences))
            persist(current)
            # Hub owns prediction and resource queues. Each worker only submits and waits.
            if futures:
                scores = [future.result() for future in futures]
            else:
                with ThreadPoolExecutor(max_workers=len(batch)) as workers:
                    scores = list(workers.map(oracle.compute, [s for s, _ in batch]))
            for (sequence, gain), score in zip(batch, scores, strict=True):
                attempted_sequences.add(sequence)
                i = index(sequence)
                calls.append({"sequence": sequence, "gain": gain, "score": score})
                if score is not None:
                    observed.append((representation.hard(sequence), score))
                    history.append([i, COMPUTE, score, -math.inf, math.inf])
            current["pending_compute"] = []
            if mf and len(observed)>=args.bo_refit_every:
                refit_model(number)
                observed.clear()
                current.update(correlations=gp.correlations(),training_count=len(history),model_version=model_version)
            persist(current)
        current["stop"] = reason
        emit("compute_stopped",round=number,reason=reason,compute_attempts=len(attempted_sequences),
             round_compute_count=len(calls))
        channel = BINARY if assay == FAST else TARGET
        pending_wet, chosen = [], []
        blocked = wet_seen.setdefault(assay, set())
        while len(chosen) < quota:
            posterior = information("local")
            final = number == len(schedule.rounds) and channel == TARGET
            final_policy = getattr(args, 'bo_final_policy', 'mean')
            acquisition = WetAcquisition(posterior, channel, final=final, pending=pending_wet,
                final_policy=final_policy, hit_pkd=resolve(args).hit_pkd,
                pessimistic_quantile=getattr(args, 'bo_pessimistic_quantile', .1))
            steps += 1
            ranking, diagnostics = search(acquisition, representation, sequences,
                seed=args.seed * 10000 + steps, restarts=args.bo_restarts, maxiter=args.bo_maxiter,
                blocked=blocked | set(chosen), lengths=args.bo_search_lengths)
            group_size = 1 if final and final_policy == 'pessimistic_hit' else args.bo_wet_group
            group = ranking[:min(group_size, quota - len(chosen))]
            for sequence, value in group:
                vector = representation.hard(sequence)
                if final:
                    record = dict(sequence=sequence, order=len(chosen)+1, **acquisition.selection_record(vector))
                    current.setdefault('final_selection', []).append(record)
                    emit('final_selection', round=number, **record)
                if not (final and final_policy == 'hit_probability'):
                    pending_wet.append(acquisition.fantasy(vector))
                chosen.append(sequence)
                index(sequence)
            current["wet_search"] = diagnostics
        current["pending_wet"] = chosen
        emit("wet_submitted",round=number,assay=assay,count=len(chosen),compute_attempts=len(attempted_sequences))
        persist(current)
        results = (oracle.measurements(chosen, assay) if hasattr(oracle, "measurements") else
                   [oracle.measurement(sequence, assay) for sequence in chosen])
        for sequence, measurement in zip(chosen, results, strict=True):
            blocked.add(sequence)
            if measurement is not None:
                history.append(assay_history_row(index(sequence),sequence,assay,measurement))
            current["wet"].append({"sequence": sequence, "measurement": measurement})
        current["pending_wet"] = []
        rounds.append(current)
        persist(None)
        print(f"round {number} completed: {len(calls)} public calculations, {len(chosen)} assays", flush=True)
    return {"seed": args.seed, "policy": args.compute_policy, "compute_attempts": len(attempted_sequences),
            "rounds": rounds, "best_hidden_pkd": None, "hidden_hits_pkd_ge_7": None,
            "sequence_count": len(sequences), "search": "discrete_local"}
