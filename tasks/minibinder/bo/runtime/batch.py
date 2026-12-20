"""Online C32 decisions; shared finite rollout and durable Hub request reconciliation."""
from tasks.minibinder.bo.settings import resolve
import json
import math
import os
import time

import numpy as np
import torch

from ldm_tts.engine.run_store import atomic_json_write
from tasks.minibinder.bo.policies import batch_rollout as light
from tasks.minibinder.bo.policies import portfolio
from tasks.minibinder.bo.contracts import DecisionContext
from tasks.minibinder.bo.modeling.observations import assay_history_row
from tasks.minibinder.bo.modeling.posterior import FrozenPosterior
from tasks.minibinder.bo.modeling.priors import sequence_prior_means
from tasks.minibinder.bo.modeling.conditioning import GaussianState
from tasks.minibinder.bo.policies.rollout import select_batch
from tasks.minibinder.core.schedule import FAST, AFFINITY
from tasks.minibinder.bo.modeling.representations import SequenceRepresentation, SequenceCovariance
from tasks.minibinder.bo.modeling.gp import fit, inputs
from tasks.minibinder.bo.modeling.kernel_audit import fit_kernel_audit, kernel_usage

VERSION = 'online-c32-purified-hits-v1'


from tasks.minibinder.bo.policies.stopping import decision_summary


def fit_posterior(sequences, history, rep, args):
    # Deterministic cumulative refit also makes crash recovery reproducible.
    torch.manual_seed(args.seed)
    vectors = torch.stack([rep.hard(s) for s in sequences])
    full = getattr(args, 'bo_full_observed', False)
    convergence = (dict(lr=.03, min_steps=200, max_steps=args.bo_fit_steps, check_every=50,
                        patience=3, rtol=1e-5, timeout_s=getattr(args,'bo_fit_timeout',300)) if full else None)
    gp = fit(history, args.bo_components, args.bo_fit_steps,
             initial_corr=args.bo_prior_correlation,
             base_kernels=[SequenceCovariance(rep, 2**q) for q in range(args.bo_components)],
             inducing_sites=None if full else vectors[torch.linspace(0, len(vectors)-1, min(12, len(vectors))).long()],
             input_values=vectors, channel_means=sequence_prior_means(args), target_sd=.2,
             prior_matrix=args.bo_prior_matrix, full_observed=full, convergence=convergence)
    with torch.no_grad():
        gp(inputs(vectors[:1], 0, vector=True))
    getattr(args, 'bo_event_log', lambda *a, **k: None)(
        'kernel_fit', **fit_kernel_audit(rep, sequences, history, args.bo_components, vectors),
        fit=gp.fit_record, correlations=gp.correlations(),
        gates=[k.base.weights() if hasattr(k.base,'weights') else None for k in gp.kernels])
    return FrozenPosterior(gp)


def choose_wet(posterior, rep, support, seen, number, args, quota=None):
    settings = resolve(args)
    quota = settings.rounds[number-1][1] if quota is None else quota
    """Identical finite policy to the rollout, including no fantasy for final hit probability."""
    n = len(support)
    mean, covariance = light.joint(posterior, rep, support+support, [1]*n+[2]*n)
    channel = 1 if settings.rounds[number-1][0] == FAST else 2
    blocked = {i for i, s in enumerate(support) if s in seen[channel]}
    ids = select_batch(GaussianState(mean, covariance), n, channel, quota, blocked,
                       final=number == len(resolve(args).rounds), group=args.bo_wet_group,
                       final_policy=args.bo_final_policy, hit_pkd=resolve(args).hit_pkd,
                       pessimistic_quantile=args.bo_pessimistic_quantile)
    return [support[i] for i in ids]


def reconcile(current, kind, oracle, save, ingest):
    """Persist the whole list before this call. PUT retries have deterministic IDs.

    All IDs are submitted before collecting, allowing Hub workers to run in parallel.
    A crash between PUT and saving its ID is harmless. Ingest and checkpoint are
    atomic at the client; re-collecting a receipt cannot duplicate a history row.
    """
    batch = current[kind]
    evaluation = 'compute.score' if kind == 'pending_c' else current['assay']
    for sequence in batch['sequences']:
        if sequence not in batch['ids']:
            batch['ids'][sequence] = oracle.submit(sequence, evaluation)
            save()
    for sequence in batch['sequences']:
        if sequence in batch['results']:
            continue
        result = oracle.collect(batch['ids'][sequence], sequence, evaluation)
        ingest(sequence, result, batch['ids'][sequence])
        batch['results'][sequence] = result
        save()


def run(args, schedule, initial, oracle, features=None):
    if not hasattr(oracle, 'submit') or not hasattr(oracle, 'collect'):
        raise ValueError('C32 online requires a durable submit/collect evaluation provider')
    settings = resolve(args, schedule)
    args.experiment_settings = settings
    path = args.out_dir / 'sequence-bo-progress.json'
    policies = dict(compute=getattr(args, 'bo_compute_list_policy', 'mfkg'),
                    wet=getattr(args, 'bo_wet_policy', 'heuristic'))
    local_search = getattr(args, 'bo_batch_optimizer', 'portfolio') == 'local_search'
    if local_search:
        policies['batch_optimizer'] = 'local_search'
    version = portfolio.VERSION if 'rollout_portfolio' in policies.values() else VERSION
    rep = SequenceRepresentation(args.bo_kernel, features, args.model_cache, args.encoder_device)
    if path.exists():
        state = json.loads(path.read_text(encoding='utf-8'))
        if state.get('version') != version or state.get('list_policies', policies) != policies:
            raise ValueError('cannot resume a different decision implementation')
        from tasks.minibinder.bo.modeling.features import SequenceFeatures
        rep.features.update({s: SequenceFeatures(**f) for s, f in state.get('features', {}).items()})
        rep.families.update(state.get('families', {}))
    else:
        state = dict(version=version, list_policies=policies, completed_rounds=[], current=None, history=[],
                     sequences=list(dict.fromkeys(r.sequence for r in initial if r.round == 1)),
                     compute_attempts=0, model_version=0, target_value_scale='absolute_pKd',
                     compute_stop_rule='remaining_rounds_batch', decision_version=version,
                     search='discrete_local', started_at=time.time(),
                     features={s:dict(scaffold_id=f.scaffold_id, alignment=f.alignment)
                               for s, f in rep.features.items()})
    if not state['sequences']:
        raise ValueError('initial sequences required')
    emit = getattr(args, 'bo_event_log', lambda *a, **k: None)

    def select_portfolio(posterior, seen, number, channel, seed):
        context = DecisionContext(posterior, rep, tuple(state['sequences']), tuple(state['history']), number, channel, seen, seed)
        if not local_search:
            return portfolio.decide_context(context, args).diagnostics
        from dataclasses import replace
        from tasks.minibinder.bo.policies import batch_search
        _, support, _, _, _ = portfolio.prepare(posterior, rep, state['sequences'], seen, number, channel, args, seed)
        record = batch_search.bounded_decide(replace(context, candidates=tuple(support), representers=tuple(support)), args)
        record['accepted'] = bool(record.get('confirmed') and record.get('mean_gain_hits') is not None
                                  and record['mean_gain_hits'] > args.batch_gain_threshold_hits) if channel == 0 else True
        return record

    def save():
        state['updated_at'] = time.time()
        state['features'] = {s: dict(scaffold_id=f.scaffold_id, alignment=f.alignment) for s, f in rep.features.items()}
        state['families'] = rep.families
        for attempt in range(6):
            try:
                atomic_json_write(path, state)
                break
            except PermissionError:
                if os.name != 'nt' or attempt == 5:
                    raise
                time.sleep(.05*(attempt+1))
        if hasattr(args, 'bo_status'):
            args.bo_status.update(round=(state['current'] or {}).get('round', len(state['completed_rounds'])),
                                  compute_attempts=state['compute_attempts'],
                                  ingested_ids=[r['id'] for r in getattr(oracle, 'receipts', [])])

    def add(sequence, channel, result):
        if sequence not in state['sequences']:
            state['sequences'].append(sequence)
        i = state['sequences'].index(sequence)
        if result is not None:
            row = ([i, 0, result, -math.inf, math.inf] if channel == 0 else
                   assay_history_row(i, sequence, FAST if channel == 1 else AFFINITY, result))
            state['history'].append(row)

    def seen_sets():
        result = {0:set(), 1:set(), 2:set()}
        for r in state['completed_rounds'] + ([state['current']] if state['current'] else []):
            result[0].update(c['sequence'] for c in r['calls'])
            result[1 if r['assay'] == FAST else 2].update(w['sequence'] for w in r['wet'])
        return result

    def refit(number):
        t = time.monotonic()
        posterior = fit_posterior(state['sequences'], state['history'], rep, args)
        state['model_version'] += 1
        emit('refit', round=number, model_version=state['model_version'],
             kernel=fit_kernel_audit(rep, state['sequences'], state['history'], args.bo_components),
             training_counts={str(c):sum(r[1] == c for r in state['history']) for c in range(3)},
             correlations=posterior.model.correlations(),
             covariance=posterior.model.covariance_diagnostics(),
             compute_attempts=state['compute_attempts'], elapsed_s=time.monotonic()-t)
        return posterior

    save()
    while len(state['completed_rounds']) < len(schedule.rounds):
        number = len(state['completed_rounds'])+1
        assay, quota = schedule.rounds[number-1]
        oracle.begin_round(number)
        if state['current'] is None:
            state['current'] = dict(round=number, assay=assay, calls=[], wet=[], decisions=[], phase='compute')
            save()
        current = state['current']
        if current['phase'] == 'compute_wait':
            def ingest_c(sequence, score, request_id):
                add(sequence, 0, score)
                state['compute_attempts'] += 1
                current['calls'].append(dict(sequence=sequence, score=score, request_id=request_id,
                                             decision_index=len(current['decisions'])))
            reconcile(current, 'pending_c', oracle, save, ingest_c)
            current['phase'] = 'compute'
            del current['pending_c']
            save()
            # Start a fresh decision only after all 32 results (including failures) arrive.
            continue
        if current['phase'] == 'compute':
            posterior = refit(number)
            seen = seen_sets()
            seed = args.seed*1000000+number*10000+len(current['decisions'])*100
            remaining = args.compute_ceiling-state['compute_attempts']
            if remaining < settings.compute_batch:
                decision = dict(execute=False, decision='compute_protection_ceiling',
                                mean_gain_hits=None, threshold_hits=args.batch_gain_threshold_hits)
                support = light.representatives(posterior, rep, state['sequences'], [], [], args, seed, size=settings.support_size)
            elif policies['compute'] == 'rollout_portfolio' or local_search:
                t = time.monotonic()
                artifact = args.out_dir / 'portfolio' / f'round-{number}-C-{len(current["decisions"])+1:04d}.json'
                try:
                    record = select_portfolio(posterior, seen, number, 0, seed)
                    support = record['support']
                    decision = dict(record, execute=record['accepted'], c32=record['selected_sequences'])
                    if decision['execute'] and (len(set(decision['c32'])) != settings.compute_batch or set(decision['c32']) & seen[0]):
                        raise ValueError('portfolio C32 must be 32 new sequences')
                except TimeoutError as exc:
                    # A valid baseline is streamed by the bounded worker. If
                    # preparation itself failed, pause rather than start another
                    # unbounded search after the deadline or claim zero gain.
                    atomic_json_write(artifact, dict(decision='preparation_timeout_pause', error=str(exc),
                                                      elapsed_s=time.monotonic()-t))
                    save()
                    raise
                atomic_json_write(artifact, decision)
                # Large posterior-world diagnostics stay in the artifact, not the live status.
                decision = {k: v for k, v in decision.items() if k not in ('support', 'proposals', 'searches')}
                decision.update(artifact=str(artifact), model_version=state['model_version'], estimate_s=time.monotonic()-t)
            else:
                t = time.monotonic()
                batch, records, search, proposals = light.kg_batch(
                    posterior, rep, state['sequences'], seen[0], args, seed)
                if len(set(batch)) != settings.compute_batch or set(batch) & seen[0]:
                    raise ValueError('C32 must contain 32 new distinct computation requests')
                search_s = time.monotonic()-t
                t = time.monotonic()
                support = light.representatives(posterior, rep, state['sequences'], batch, proposals, args, seed+1, size=settings.support_size)
                support_s = time.monotonic()-t
                t = time.monotonic()
                artifact = args.out_dir / 'c32' / f'round-{number}-decision-{len(current["decisions"])+1:04d}.json'
                try:
                    problem = light.build_problem(posterior, rep, support, batch, seen, number, args)
                    paths, elapsed = light.bounded_evaluate(problem, args.batch_oracle_count, seed+2,
                                                           deadline_seconds=60-(time.monotonic()-t))
                    decision = decision_summary([p['gain_hits'] for p in paths], args.batch_gain_threshold_hits)
                    atomic_json_write(artifact, dict(support=support, c32=batch, selection=records, search=search,
                                                     paths=paths, decision=decision))
                except TimeoutError as exc:
                    decision = dict(execute=False, decision='time_protection_not_convergence',
                                    mean_gain_hits=None, threshold_hits=args.batch_gain_threshold_hits,
                                    error=str(exc))
                    atomic_json_write(artifact, dict(support=support, c32=batch, decision=decision))
                decision.update(c32=batch, estimate_s=time.monotonic()-t, search_s=search_s,
                                support_s=support_s, artifact=str(artifact), model_version=state['model_version'])
            current['decisions'].append(decision)
            current['support'] = support
            decision['kernel_usage'] = kernel_usage(rep, support, args.bo_components)
            emit('batch_compute_decision', **dict(decision, round=number, compute_attempts=state['compute_attempts']))
            print(f"round {number} | C32 gain={decision['mean_gain_hits']} | threshold={args.batch_gain_threshold_hits} | {decision['decision']}", flush=True)
            if decision['execute']:
                current['phase'] = 'compute_wait'
                current['pending_c'] = dict(sequences=decision['c32'], ids={}, results={})
                save()  # Entire accepted batch exists before any Hub submission.
                continue
            current['stop'] = decision['decision']
            if (policies['wet'] == 'rollout_portfolio' or local_search) and number < len(settings.rounds):
                artifact = args.out_dir / 'portfolio' / f'round-{number}-wet.json'
                try:
                    wet_record = select_portfolio(posterior, seen, number, 1 if settings.rounds[number-1][0] == FAST else 2, seed+700000)
                    chosen = wet_record['selected_sequences']
                    current['support'] = wet_record['support']
                except TimeoutError as exc:
                    atomic_json_write(artifact, dict(decision='preparation_timeout_pause', error=str(exc)))
                    save()
                    raise
                atomic_json_write(artifact, wet_record)
                current['wet_selection'] = {k: v for k, v in wet_record.items() if k not in ('support', 'proposals', 'searches')}
                current['wet_selection']['artifact'] = str(artifact)
                emit('wet_portfolio_decision', **dict(current['wet_selection'], round=number))
            else:
                chosen = choose_wet(posterior, rep, support, seen, number, args, quota)
            if len(chosen) != quota or len(set(chosen)) != quota or set(chosen) & seen[1 if settings.rounds[number-1][0] == FAST else 2]:
                raise ValueError('invalid frozen wet portfolio batch')
            current['pending_wet'] = dict(sequences=chosen, ids={}, results={})
            current['phase'] = 'wet_wait'
            current['final_policy'] = args.bo_final_policy if number == len(resolve(args).rounds) else None
            current['final_fantasy'] = None if args.bo_final_policy == 'hit_probability' else args.bo_final_policy
            save()
            emit('wet_submitted', round=number, assay=assay, count=len(chosen),
                 kernel=kernel_usage(rep, chosen, args.bo_components),
                 compute_attempts=state['compute_attempts'], final_policy=current['final_policy'])
        if current['phase'] == 'wet_wait':
            def ingest_wet(sequence, measurement, request_id):
                add(sequence, 1 if assay == FAST else 2, measurement)
                current['wet'].append(dict(sequence=sequence, measurement=measurement, request_id=request_id))
            reconcile(current, 'pending_wet', oracle, save, ingest_wet)
            current['phase'] = 'completed'
            del current['pending_wet']
            state['completed_rounds'].append(current)
            state['current'] = None
            save()
            print(f"round {number} completed: {len(current['calls'])} calculations; {len(current['wet'])} assays", flush=True)
    return dict(seed=args.seed, policy=args.compute_policy, compute_attempts=state['compute_attempts'],
                rounds=state['completed_rounds'], sequence_count=len(state['sequences']),
                search='discrete_local', decision_version=version, elapsed_s=time.time()-state['started_at'])
