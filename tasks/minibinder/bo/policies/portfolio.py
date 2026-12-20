"""Whole-batch policy search. Only public posterior moments enter this module.

Root actions compete on shared posterior worlds; continuation uses the inexpensive
legacy wet policy, with no nested portfolio, sequence search or GP refitting.
"""
from tasks.minibinder.bo.settings import DEFAULT_HIT_PKD
import math
import multiprocessing as mp
import time
from types import SimpleNamespace

import numpy as np
import torch
from scipy.special import ndtr, ndtri, xlogy

from tasks.minibinder.bo.policies import batch_rollout as light
from tasks.minibinder.bo.modeling.conditioning import GaussianState
from tasks.minibinder.bo.policies.rollout import select_batch, trajectory
from tasks.minibinder.bo.search.acquisition import WetAcquisition
from tasks.minibinder.bo.search.sequences import search

from tasks.minibinder.bo.settings import ExperimentSettings, resolve

VERSION = 'cbq-portfolio-hits-v1'
POLICIES = {0: ('mfkg', 'ucb', 'ucb_then_variance'),
            1: ('positivity', 'entropy', 'balanced', 'ucb_then_variance'),
            2: ('ucb', 'hit_probability', 'variance', 'ucb_then_variance')}


def priority(mean, variance, policy, hit_pkd=DEFAULT_HIT_PKD):
    variance = np.maximum(variance, 0.)
    if policy == 'variance':
        return variance
    if policy == 'ucb':
        return mean + np.sqrt(variance)
    if policy == 'hit_probability':
        return ndtr((mean-hit_pkd)/np.sqrt(np.maximum(variance, 1e-12)))
    p = ndtr(mean / np.sqrt(1+variance))
    if policy == 'positivity':
        return p
    entropy = -(xlogy(p, p)+xlogy(1-p, 1-p))/math.log(2)
    if policy == 'entropy':
        return entropy
    if policy == 'balanced':
        return .5*(p+entropy)
    raise ValueError('unknown portfolio policy: '+policy)


class SearchPriority(WetAcquisition):
    def __init__(self, posterior, channel, policy, hit_pkd=DEFAULT_HIT_PKD):
        super().__init__(posterior, channel)
        self.policy = policy
        self.hit_pkd = hit_pkd

    def forward(self, X):
        mean, variance = self.moments(X)
        scores = priority(mean.detach().cpu().numpy(), variance.detach().cpu().numpy(), self.policy, self.hit_pkd)
        return torch.as_tensor(scores, dtype=X.dtype, device=X.device)


def propose(state, size, channel, policy, excluded=(), quota=32, group=4, quadrature=32, hit_pkd=DEFAULT_HIT_PKD):
    """State order B, Q, C. Independent temporary state per proposed list."""
    offsets = {0: 2*size, 1: 0, 2: size}
    offset = offsets[channel]
    temporary = state.clone()
    blocked = set(excluded)
    if size-len(blocked) < quota:
        raise ValueError('not enough eligible candidates')
    # Preserve existing wet baseline exactly, including its fantasy convention.
    if channel in (1, 2) and policy == ('positivity' if channel == 1 else 'ucb'):
        ids = select_batch(temporary, size, channel, quota, blocked, group=group)
        return ids, dict(policy=policy, group=group, fantasy='legacy_expected_curvature' if channel == 1 else 'mean')
    chosen, groups = [], []
    nodes, weights = np.polynomial.legendre.leggauss(quadrature)
    z, weights = ndtri((nodes+1)/2), weights/2
    refs = np.argsort(-state.mean[size:2*size], kind='stable')[:16] + size
    while len(chosen) < quota:
        mode = 'ucb' if policy == 'ucb_then_variance' and not chosen else (
            'variance' if policy == 'ucb_then_variance' else policy)
        if mode == 'mfkg':
            scores = np.full(size, -np.inf)
            for i in range(size):
                if i in blocked:
                    continue
                ids = np.unique(np.r_[size+i, refs])
                qmu = temporary.mean[ids]
                slope = temporary.column(offset+i)[ids]/math.sqrt(temporary.variance[offset+i]+.04)
                scores[i] = max(0., float(weights @ np.max(qmu[:, None]+slope[:, None]*z, axis=0)-qmu.max()))
            take = 1
        else:
            scores = priority(temporary.mean[offset:offset+size], temporary.variance[offset:offset+size], mode, hit_pkd)
            take = group
        scores = scores.copy()
        if blocked:
            scores[list(blocked)] = -np.inf
        batch = np.argsort(-scores, kind='stable')[:min(take, quota-len(chosen))].tolist()
        groups.append(dict(policy=mode, indices=batch, scores=[float(scores[i]) for i in batch]))
        # Capture B curvature before updating any member of the mini-batch.
        noises = []
        for j in batch:
            if channel == 1:
                m = temporary.mean[offset+j]
                p = np.clip(ndtr(m), 1e-8, 1-1e-8)
                phi2 = math.exp(-m*m)/(2*math.pi)
                noises.append(math.sqrt(max(1e-8, p*(1-p)/max(phi2, 1e-12))))
            else:
                noises.append(.2 if channel == 0 else .25)
        if policy != 'hit_probability':
            for j, noise in zip(batch, noises):
                i = offset+j
                temporary.condition(i, value=temporary.mean[i], noise=noise)
        chosen.extend(batch)
        blocked.update(batch)
    return chosen, dict(policy=policy, group=1 if policy == 'mfkg' else group,
                        fantasy='none' if policy == 'hit_probability' else 'expected_curvature' if channel == 1 else 'mean',
                        groups=groups)


def summary(values, denominator=None):
    denominator = ExperimentSettings().purified_slots if denominator is None else denominator
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ArithmeticError('invalid paired rollout estimates')
    mean = float(values.mean())
    se = float(values.std(ddof=1)/math.sqrt(len(values)))
    return dict(mean_gain_hits=mean, paired_se_hits=se, interval95_hits=[mean-1.96*se, mean+1.96*se],
                gain_fraction=mean/denominator, denominator=denominator, paths=len(values))


def worlds(problem, count, seed):
    rng = np.random.default_rng(seed)
    n = problem['size']
    return (problem['mean'] + rng.standard_normal((count, 3*n)) @ problem['factor'].T,
            rng.standard_normal((count, len(problem.get('settings', ExperimentSettings()).rounds), n)), rng.standard_normal((count, n)))


def values(problem, actions, draws, deadline):
    """One coherent function/noise per world for every competing root action."""
    latent, noise, cn = draws
    n, channel = problem['size'], problem['channel']
    result = {name: [] for name in actions}
    for k in range(len(latent)):
        for name, batch in actions.items():
            if time.monotonic() > deadline:
                raise TimeoutError('portfolio rollout deadline exceeded')
            state = GaussianState(problem['mean'], problem['covariance'])
            if channel == 0 and batch is not None:
                for j in batch:
                    state.condition(2*n+j, value=latent[k, 2*n+j]+.2*cn[k, j], noise=.2)
            trace = trajectory(state, latent[k], noise[k], n, problem['number'],
                seen=problem['seen'], group=problem.get('settings', ExperimentSettings()).group, final_policy='hit_probability',
                schedule=problem.get('settings', ExperimentSettings()).rounds,
                hit_pkd=problem.get('settings', ExperimentSettings()).hit_pkd,
                first_batch=batch if channel != 0 else None)
            result[name].append(sum(trace['purified_hits_by_round'].values()))
    return result


def compare(problem, actions, count, seed, threshold, deadline):
    """Screen all actions; independently confirm one winner without re-selection."""
    base = 'no_compute' if problem['channel'] == 0 else next(iter(actions))
    actions = dict(actions)
    if problem['channel'] == 0:
        actions = {'no_compute': None, **actions}
    # Same set means the same physical batch; ordering is canonical for ADF receipts.
    unique, aliases = {}, {}
    for name, batch in actions.items():
        key = None if batch is None else tuple(sorted(batch))
        alias = next((a for a, ids in unique.items() if (None if ids is None else tuple(sorted(ids))) == key), None)
        if alias is not None:
            aliases[name] = alias
        else:
            unique[name] = None if batch is None else sorted(batch)
    screen = values(problem, unique, worlds(problem, count, seed), deadline)
    base_values = np.asarray(screen[base])
    gains = {name: summary(np.asarray(v)-base_values, problem.get('settings', ExperimentSettings()).purified_slots) for name, v in screen.items()}
    winner = max(gains, key=lambda name: gains[name]['mean_gain_hits'])
    # Stable dict order breaks ties in favor of baseline. No second-best after confirmation.
    if winner == base:
        confirmed = summary(np.zeros(count), problem.get('settings', ExperimentSettings()).purified_slots)
    else:
        confirm = values(problem, {base: unique[base], winner: unique[winner]},
                         worlds(problem, count, seed+10000019), deadline)
        confirmed = summary(np.asarray(confirm[winner])-np.asarray(confirm[base]), problem.get('settings', ExperimentSettings()).purified_slots)
    accepted = winner != base and confirmed['mean_gain_hits'] > threshold
    selected = winner if accepted else base
    return dict(version=VERSION, baseline=base, screen=gains, aliases=aliases, screened_winner=winner,
                confirmation=confirmed, confirmation_seed=seed+10000019, screen_seed=seed,
                selected_policy=selected, selected_indices=unique[selected], threshold_hits=threshold,
                accepted=accepted, uncertain=confirmed['interval95_hits'][0] <= threshold <= confirmed['interval95_hits'][1],
                continuation='fixed B positivity / Q4-5 UCB / Q6 hit_probability; no future C',
                **confirmed)


def prepare(posterior, rep, history, seen, number, channel, args, seed, support=None, progress=lambda value: None):
    started = time.monotonic()
    settings = resolve(args)
    diagnostics = []
    progress(dict(stage='candidate_search'))
    if support is None:
        proposals = []
        strata = []
        priorities = ('ucb', 'variance') if channel == 0 else (
            ('positivity', 'entropy', 'balanced', 'ucb', 'variance') if channel == 1 else
            ('ucb', 'hit_probability', 'variance'))
        # Bounded distinct searches, all based only on public posterior moments.
        for j, policy in enumerate(priorities):
            acq = SearchPriority(posterior, channel, policy, settings.hit_pkd)
            ranking, info = search(acq, rep, history[-128:], seed=seed+j, blocked=seen[channel],
                                   lengths=args.bo_search_lengths, optimizer='discrete_local')
            proposals.extend(s for s, _ in ranking[:96])
            strata.append([s for s, _ in ranking[:96]])
            diagnostics.append(dict(policy=policy, diagnostics=info))
        if channel == 0:
            kg, _, info, candidates = light.kg_batch(posterior, rep, history[-128:], seen[0], args, seed+99)
            proposals = kg + candidates[:96] + proposals
            strata.insert(0, kg+candidates[:96])
            diagnostics.append(dict(policy='mfkg', diagnostics=info))
        # Require explicit coverage of each search, then fill using existing visible-only support builder.
        mandatory = []
        for i in range(max(map(len, strata))):
            for stratum in strata:
                if i < len(stratum) and stratum[i] not in mandatory:
                    mandatory.append(stratum[i])
            if len(mandatory) >= 320:
                break
        mandatory = mandatory[:320]
        support = light.representatives(posterior, rep, history, mandatory, proposals, args, seed+222, size=settings.support_size)
        # Enough eligibility even if most history has already been measured.
        if sum(s not in seen[channel] for s in support) < settings.quota(number, channel):
            raise ValueError(f'portfolio support has fewer than {settings.quota(number, channel)} eligible candidates')
    search_s = time.monotonic()-started
    progress(dict(stage='joint_posterior', search_s=search_s))
    n = len(support)
    mu, cov = light.joint(posterior, rep, support*3, [1]*n+[2]*n+[0]*n)
    factor, jitter = light.factor(cov)
    posterior_s = time.monotonic()-started-search_s
    progress(dict(stage='baseline_batches', search_s=search_s, posterior_s=posterior_s))
    lookup = {s: i for i, s in enumerate(support)}
    seen_ids = {c: {lookup[s] for s in seen[c] if s in lookup} for c in (0, 1, 2)}
    problem = dict(mean=mu, covariance=cov, factor=factor, jitter=jitter, size=n,
                   settings=settings, channel=channel, number=number, seen={c: seen_ids[c] for c in (1, 2)})
    policies = ('hit_probability',) if number == len(settings.rounds) and channel == 2 else POLICIES[channel]
    actions, records = {}, {}
    for policy in policies:
        actions[policy], records[policy] = propose(GaussianState(mu, cov), n, channel, policy,
                                                  seen_ids[channel], quota=settings.quota(number, channel), group=settings.group,
                                                  quadrature=args.bo_mf_quadrature, hit_pkd=settings.hit_pkd)
    return problem, support, actions, records, dict(searches=diagnostics, prepare_s=time.monotonic()-started,
        search_s=search_s, posterior_s=posterior_s,
        batch_s=time.monotonic()-started-search_s-posterior_s,
        encoding=dict(getattr(rep, 'encoding_stats', {})))


def decide(posterior, rep, history, seen, number, channel, args, seed, deadline_seconds=60., support=None,
           publish=lambda value: None, progress=lambda value: None):
    started = time.monotonic()
    settings = resolve(args)
    problem, support, actions, records, timings = prepare(posterior, rep, history, seen, number, channel, args, seed, support, progress)
    base = next(iter(actions))
    fallback = dict(version=VERSION, round=number, channel=channel, support=support,
        selected_policy='no_compute' if channel == 0 else base,
        selected_indices=None if channel == 0 else actions[base],
        selected_sequences=[] if channel == 0 else [support[i] for i in actions[base]],
        accepted=False, mean_gain_hits=None, paired_se_hits=None, time_protection=True,
        decision='time_protection_not_convergence' if channel == 0 else 'time_protection_legacy_policy',
        **timings)
    publish(fallback)
    progress(dict(stage='rollout', **timings))
    rollout_start = time.monotonic()
    if number == len(settings.rounds) and channel == 2:
        selected = actions['hit_probability']
        result = dict(version=VERSION, selected_policy='hit_probability', selected_indices=selected,
                      accepted=False, decision='terminal_probability', mean_gain_hits=None)
    else:
        result = compare(problem, actions, args.batch_oracle_count, seed+333,
                         args.batch_gain_threshold_hits if channel == 0 else 0., started+deadline_seconds)
        result['decision'] = ('execute' if result['accepted'] else 'gain_not_above_threshold') if channel == 0 else (
            'replace_baseline' if result['accepted'] else 'keep_baseline')
    if time.monotonic()-started > deadline_seconds:
        raise TimeoutError('portfolio preparation/selection deadline exceeded')
    result.update(round=number, channel=channel, support=support,
                  proposals={k: dict(sequences=[support[i] for i in ids], **records[k]) for k, ids in actions.items()},
                  selected_sequences=[] if result['selected_indices'] is None else [support[i] for i in result['selected_indices']],
                  elapsed_s=time.monotonic()-started, rollout_s=time.monotonic()-rollout_start, **timings)
    return result


def _child(connection, payload):
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            result = decide(*payload, publish=lambda r: connection.send(('baseline', r)),
                            progress=lambda r: connection.send(('stage', r)))
            rep = payload[1]
            result['features'] = rep.features
            result['families'] = rep.families
            connection.send(('ok', result))
    except BaseException as exc:
        connection.send(('error', type(exc).__name__+': '+str(exc)))
    finally:
        connection.close()


def bounded_decide(posterior, rep, history, seen, number, channel, args, seed, deadline_seconds=None):
    """Hard deadline includes child setup, search, encoding, covariance and rollouts."""
    deadline_seconds = getattr(args,'bo_decision_timeout',60) if deadline_seconds is None else deadline_seconds
    started = time.monotonic()
    safe = SimpleNamespace(bo_search_lengths=args.bo_search_lengths, bo_mf_quadrature=args.bo_mf_quadrature,
                           bo_acquisition_optimizer='discrete_local', batch_oracle_count=args.batch_oracle_count,
                           batch_gain_threshold_hits=args.batch_gain_threshold_hits, experiment_settings=resolve(args))
    ctx = mp.get_context('spawn')
    receive, send = ctx.Pipe(duplex=False)
    process = ctx.Process(target=_child, args=(send, (posterior, rep, history, seen, number, channel, safe, seed, deadline_seconds)))
    process.start()
    send.close()
    try:
        baseline, stage = None, dict(stage='process_setup')
        while receive.poll(max(0., deadline_seconds-(time.monotonic()-started))):
            try:
                kind, result = receive.recv()
            except EOFError as exc:
                raise RuntimeError('portfolio child exited without a result') from exc
            if kind == 'stage':
                stage = result
            elif kind == 'baseline':
                baseline = result
            elif kind == 'error':
                if not result.startswith('TimeoutError:'):
                    raise RuntimeError(result)
                break
            elif kind == 'ok':
                rep.features.update(result.pop('features'))
                rep.families.update(result.pop('families'))
                if time.monotonic()-started <= deadline_seconds:
                    return dict(result, total_elapsed_s=time.monotonic()-started)
                break
            if time.monotonic()-started >= deadline_seconds:
                break
        if baseline is None:
            raise TimeoutError('portfolio hard timeout before baseline; stage='+stage['stage']+'; not zero gain')
        return dict(baseline, timeout_stage=stage, total_elapsed_s=time.monotonic()-started)
    finally:
        receive.close()
        process.join(timeout=.05)
        if process.is_alive():
            process.terminate()
            process.join(timeout=2)
        if process.is_alive():
            process.kill()
            process.join()


def decide_context(context, args, *, bounded=True):
    """Typed policy entry; context contains no Hub or evaluation client."""
    from tasks.minibinder.bo.contracts import BatchProposal, DecisionResult
    function = bounded_decide if bounded else decide
    record = function(context.posterior, context.representation, list(context.sequences),
                      context.seen, context.round, context.channel, args, context.seed)
    strategy = record['selected_policy']
    fantasy = 'none' if strategy == 'hit_probability' else 'binary_variance' if context.channel == 1 else 'mean'
    proposal = BatchProposal(tuple(record['selected_sequences']), strategy, 4, fantasy)
    return DecisionResult(proposal, bool(record.get('accepted', True)), record.get('mean_gain_hits'),
                          record.get('paired_se_hits'), record.get('decision', strategy), record)
