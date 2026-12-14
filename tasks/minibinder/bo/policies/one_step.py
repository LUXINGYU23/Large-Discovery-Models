"""One auxiliary batch followed by a quantitative recommendation, with no trajectory.

All values are expected hits in ONE recommendation. Joint noisy readouts are
shared across competing batches. C conditioning is exact; B uses probit ADF.
Only public posterior moments enter this module.
"""
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import ndtr

from tasks.minibinder.bo.modeling.conditioning import GaussianState
from tasks.minibinder.bo.policies import portfolio as p
from tasks.minibinder.bo.policies import batch_rollout as light
from tasks.minibinder.bo.settings import resolve
from tasks.minibinder.core.schedule import AFFINITY

VERSION = 'one-step-quantitative-recommendation-hits-v1'


def hit_probabilities(mean, variance, threshold):
    variance = np.maximum(variance, 0.)
    result = ndtr((mean-threshold)/np.sqrt(np.maximum(variance, 1e-20)))
    return np.where(variance == 0, np.asarray(mean) >= threshold, result)


def top_value(mean, variance, quota, threshold):
    probabilities = hit_probabilities(mean, variance, threshold)
    if probabilities.shape[-1] < quota:
        raise ValueError('not enough unpurified candidates for the recommendation')
    return np.partition(probabilities, -quota, axis=-1)[..., -quota:].sum(axis=-1)


def worlds(problem, count, seed):
    """Joint noisy observations of only the CURRENT auxiliary channel."""
    n, channel = problem['size'], problem['channel']
    if channel not in (0, 1):
        raise ValueError('one-step fantasies are only for C/B')
    offset = 2*n if channel == 0 else 0
    key = '_one_step_observation_factor'
    if key not in problem:
        covariance = problem['covariance'][offset:offset+n, offset:offset+n].copy()
        covariance.flat[::n+1] += .2**2 if channel == 0 else 1.
        factor, jitter = light.factor(covariance)
        problem[key] = factor
        problem['observation_jitter'] = jitter
    rng = np.random.default_rng(seed)
    draws = problem['mean'][offset:offset+n] + rng.standard_normal((count, n)) @ problem[key].T
    return draws if channel == 0 else (draws >= 0)


def values(problem, actions, draws, deadline):
    n, channel = problem['size'], problem['channel']
    qids = np.array([n+i for i in range(n) if i not in problem['seen'][2]], dtype=int)
    mean, covariance = problem['mean'], problem['covariance']
    qmean, qvariance = mean[qids], np.diag(covariance)[qids]
    quota, threshold = problem['recommendation_quota'], problem['settings'].hit_pkd
    base = float(top_value(qmean, qvariance, quota, threshold))
    results = {}
    for name, batch in actions.items():
        if time.monotonic() >= deadline:
            raise TimeoutError('one-step batch valuation timed out')
        if batch is None:
            results[name] = np.full(len(draws), base)
            continue
        batch = np.array(sorted(set(batch)), dtype=int)
        offset = 2*n if channel == 0 else 0
        ids = offset+batch
        cross = covariance[np.ix_(qids, ids)]
        # Exact zero information invariant, unaffected by sampling or jitter.
        if not np.any(cross):
            results[name] = np.full(len(draws), base)
        elif channel == 0:
            obs_cov = covariance[np.ix_(ids, ids)] + np.eye(len(ids))*.2**2
            gain = cho_solve(cho_factor(obs_cov, lower=True), cross.T).T
            conditional_mean = qmean + (draws[:, batch]-mean[ids]) @ gain.T
            conditional_variance = qvariance - np.sum(gain*cross, axis=1)
            if conditional_variance.min() < -1e-7:
                raise ArithmeticError('one-step C conditioning lost positive semidefiniteness')
            results[name] = top_value(conditional_mean, conditional_variance, quota, threshold)
        else:
            # Retain only Q and the observed B sites. The unobserved B/C sites
            # have no role in this one-step objective; this is exact marginalization.
            joint_ids = np.r_[qids, ids]
            cov = covariance[np.ix_(joint_ids, joint_ids)]
            outcomes = []
            for row in draws:
                if time.monotonic() >= deadline:
                    raise TimeoutError('one-step binary valuation timed out')
                state = GaussianState(mean[joint_ids], cov, capacity=len(ids))
                for j, site in enumerate(batch):
                    state.condition(len(qids)+j, kind='binary', value=int(row[site]))
                outcomes.append(top_value(state.mean[:len(qids)], state.variance[:len(qids)], quota, threshold))
            results[name] = np.asarray(outcomes)
        if not np.isfinite(results[name]).all():
            raise ArithmeticError('nonfinite one-step recommendation value')
    return results


def prediction_summary(problem, indices):
    n, channel = problem['size'], problem['channel']
    ids = np.asarray(indices, dtype=int)
    offset = {0: 2*n, 1: 0, 2: n}[channel]
    variance = np.diag(problem['covariance'])
    return [dict(index=int(i), channel_mean=float(problem['mean'][offset+i]),
                 channel_sd=float(np.sqrt(max(variance[offset+i], 0))),
                 quantitative_hit_probability=float(hit_probabilities(problem['mean'][n+i],
                     variance[n+i], problem['settings'].hit_pkd))) for i in ids]


def decide(context, args, *, deadline_seconds=60, publish=lambda record: None):
    from .batch_search import optimize
    started = time.monotonic()
    settings = context.settings or resolve(args)
    args.experiment_settings = settings
    support = list(context.candidates)
    if not support or len(support) != len(set(support)):
        raise ValueError('one-step requires a nonempty unique frozen research pool')
    problem, support, actions, records, timing = p.prepare(context.posterior, context.representation,
        list(context.sequences), context.seen, context.round, context.channel, args, context.seed, support=support)
    problem['blocked'] = {i for i, s in enumerate(support) if s in context.seen[context.channel]}
    problem['recommendation_quota'] = next(count for assay, count in settings.rounds[context.round-1:] if assay == AFFINITY)
    n = len(support)
    if n-len(problem['seen'][2]) < problem['recommendation_quota']:
        raise ValueError('one-step research pool needs more eligible quantitative candidates')
    if n-len(problem['blocked']) < settings.quota(context.round, context.channel):
        raise ValueError('one-step research pool needs more eligible assay candidates')

    def deliver(record):
        ids = record['selected_indices']
        output = dict(record, version=VERSION, acquisition_horizon='one_step',
            utility='expected hits in one quantitative recommendation',
            recommendation_quota=problem['recommendation_quota'],
            support=support, selected_sequences=[support[i] for i in ids],
            prediction_summary=[dict(row, sequence=support[row['index']]) for row in prediction_summary(problem, ids)],
            proposals=records, elapsed_s=time.monotonic()-started)
        publish(output)
        return output

    if context.channel == 2:
        terminal = context.round == len(settings.rounds)
        policy = 'hit_probability' if terminal else 'ucb'
        return deliver(dict(selected_indices=actions[policy], selected_policy=policy, confirmed=True,
            decision='terminal_probability' if terminal else 'fixed_quantitative_ucb',
            fantasy='none' if terminal else 'mean', search=[], mean_gain_hits=None))
    result = optimize(problem, actions, seed=context.seed+333, deadline=started+deadline_seconds,
        generations=0 if getattr(args, 'bo_batch_optimizer', 'local_search') == 'portfolio' else 4,
        confirm_paths=settings.oracle_count, value_function=values, draw_function=worlds,
        one_step=True, publish=deliver)
    # Host-only alpha relative to no observation for the actually selected batch.
    independent = worlds(problem, settings.oracle_count, result['confirmation_seed'])
    vals = values(problem, {'selected': result['selected_indices'], 'no_observation': None},
                  independent, started+deadline_seconds)
    result['one_step_information_gain'] = p.summary(vals['selected']-vals['no_observation'], problem['recommendation_quota'])
    result.update(timing)
    return deliver(result)
