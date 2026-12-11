"""Cost-gated, paired policy rollouts for the online sequence search.

Only a visible posterior enters this module. No evaluation service is called.
KG/MES searches propose roots; rollouts determine whether to execute one.
"""
import math
import time

import numpy as np
import torch

from tasks.minibinder.bo.policies.rollout import RolloutProblem, UTILITY_VERSION
from tasks.minibinder.bo.modeling.representations import ALPHABET
from tasks.minibinder.bo.search.acquisition import WetAcquisition
from tasks.minibinder.bo.search.sequences import search
from tasks.minibinder.bo.policies.multi_fidelity import MultiFidelityValue
from tasks.minibinder.bo.modeling.gp import inputs

ROLLOUT_VERSION = 'paired-policy-cost-v1'


def cost_gate(record, cost, threshold):
    """After refinement use the paired mean, including when the CI crosses zero."""
    gain, se = float(record['gain']), float(record['paired_se'])
    if not all(math.isfinite(x) for x in (gain, se, cost, threshold)) or se < 0 or cost <= 0 or threshold < 0:
        raise ArithmeticError('invalid rollout gain, error or cost')
    penalty = cost * threshold
    delta = gain - penalty
    lo, hi = delta - 1.96*se, delta + 1.96*se
    return dict(compute_gain=gain, paired_se=se, cost_penalty=penalty,
                net_gain=delta, net_interval95=[lo, hi], uncertain=lo <= 0 <= hi,
                decision='compute' if delta > 0 else 'rollout_below_cost',
                decision_policy='midpoint', unit_cost=cost, cost_threshold=threshold)


def estimate(problem, horizon, paths, seed, cost, threshold, emit):
    """Independent confirmation of the two screen winners; fixed roots/support."""
    records = problem.evaluate(paths[0], seed, horizons=(horizon,))
    selected = [r['root'] for r in sorted(records, key=lambda r: -r['gain'])[:2]]
    emit(stage='screen', records=records, selected_roots=selected)
    for stage, count, offset in [('confirm', paths[1], 1000003), ('dense', paths[2], 2000003)]:
        records = problem.evaluate(count, seed+offset, roots=selected, horizons=(horizon,))
        decisions = [cost_gate(r, cost, threshold) for r in records]
        emit(stage=stage, records=records, decisions=decisions)
        # A definite pass can be executed; definite failure of both can stop.
        passing = [i for i, d in enumerate(decisions) if d['net_interval95'][0] > 0]
        if passing:
            winner = max(passing, key=lambda i: records[i]['gain'])
            break
        if all(d['net_interval95'][1] <= 0 for d in decisions) or stage == 'dense':
            winner = max(range(len(records)), key=lambda i: records[i]['gain'])
            break
    result = {**records[winner], **decisions[winner]}
    result.update(used_mean_fallback=result['uncertain'], precision_stage=stage)
    return result


def candidates(posterior, rep, sequences, blocked, args, seed, refinement):
    """Dynamic roots/support, independent of worker count and candidate files."""
    rng = np.random.default_rng(seed)
    def random_sequence():
        return ''.join(rng.choice(list(ALPHABET), int(rng.choice(args.bo_search_lengths))))
    extra = [random_sequence() for _ in range(8+4*refinement)]
    options = dict(seed=seed, restarts=args.bo_restarts*(1+refinement),
                   maxiter=args.bo_maxiter, lengths=args.bo_search_lengths)
    mean, _ = search(WetAcquisition(posterior, 2, final=True), rep, sequences+extra, **options)
    ucb, _ = search(WetAcquisition(posterior, 2, final=False), rep, sequences+extra, **options)
    refs = list(dict.fromkeys([s for s, _ in mean[:16]]+extra+sequences[:16]))
    sites = torch.stack([rep.hard(s) for s in refs])
    acquisition = MultiFidelityValue(posterior, args.compute_acquisition, 0, sites,
                                    seed=seed, samples=args.bo_mf_samples, integration=args.bo_mf_quadrature)
    ranked, diagnostics = search(acquisition, rep, sequences+extra, blocked=blocked, **options)
    roots, origins = [], []
    for origin, proposals, quota in [(args.compute_acquisition, ranked, 4), ('mean', mean, 2),
                                      ('new', [(s, None) for s in extra], 2)]:
        accepted = 0
        for s, _ in proposals:
            if s not in blocked and s not in roots:
                roots.append(s); origins.append(origin); accepted += 1
                if accepted == quota:
                    break
        while accepted < quota:
            s = random_sequence()
            if s not in blocked and s not in roots:
                roots.append(s); origins.append(origin+'_random_fill'); accepted += 1
    size = args.rollout_stop_sizes[refinement]
    head = list(dict.fromkeys(roots+[s for s, _ in mean[:16]]+[s for s, _ in ucb[:16]]))
    history = [s for s in sequences if s not in head]
    # Limit history to half the support so long campaigns still explore new sites.
    if len(history) > size//2:
        history = [history[i] for i in sorted(rng.choice(len(history), size//2, replace=False))]
    support = list(dict.fromkeys(head+history))
    while len(support) < size:
        if len(support) % 2:
            parent = sequences[int(rng.integers(len(sequences)))]; v = list(parent)
            for i in rng.choice(len(v), int(rng.integers(1, 3)), replace=False):
                v[i] = str(rng.choice(list(ALPHABET.replace(v[i], ''))))
            s = ''.join(v)
            rep.hard(s, parent=parent)
        else:
            s = random_sequence()
        if s not in support:
            support.append(s)
    return roots, origins, support[:size], diagnostics


def choose(posterior, rep, sequences, blocked, seen_sequences, args, number, seed, emit):
    """Try normal search, then a larger independent search before stopping."""
    started = time.monotonic()
    for refinement in (0, 1):
        roots, origins, support, diagnostics = candidates(
            posterior, rep, sequences, blocked, args, seed+refinement*3000017, refinement)
        vectors = torch.stack([rep.hard(s) for s in support])
        root_vectors = torch.stack([rep.hard(s) for s in roots])
        query = torch.cat((inputs(vectors, 1, vector=True), inputs(vectors, 2, vector=True),
                           inputs(root_vectors, 0, vector=True)))
        with torch.no_grad():
            mean, covariance = posterior.joint(query)
        lookup = {s: i for i, s in enumerate(support)}
        seen = {c: {lookup[s] for s in seen_sequences.get(c, ()) if s in lookup} for c in (1, 2)}
        problem = RolloutProblem(mean.cpu().numpy(), covariance.cpu().numpy(), len(support), len(roots),
                                 start_round=number, group=args.bo_wet_group, seen=seen,
                                 final_policy=getattr(args, 'bo_final_policy', 'mean'),
                                 hit_pkd=9-math.log10(getattr(args, 'bo_hit_kd_nm', 100.)),
                                 pessimistic_quantile=getattr(args, 'bo_pessimistic_quantile', .1),
                                 utility=getattr(args, 'rollout_utility', 'best_pkd'),
                                 target_sd=getattr(getattr(posterior, 'model', None), 'target_sd', .2))
        # Root sequences and support are logged once per search; samples never become observations.
        emit('rollout_search', refinement=refinement, roots=roots, origins=origins,
             representer_sequences=support, diagnostics=diagnostics, joint_jitter=problem.jitter,
             final_policy=problem.final_policy, hit_pkd=problem.hit_pkd,
             utility=problem.utility, utility_version=(UTILITY_VERSION if problem.utility=='purified_hit_fraction'
                                                      else 'best-latent-all-future-assays-v1'), denominator=3*problem.quota,
             pessimistic_quantile=problem.pessimistic_quantile)
        def precision(**record):
            emit('rollout_precision', refinement=refinement, **record)
        result = estimate(problem, args.compute_stop_rule, args.rollout_stop_paths,
                          seed+refinement*4000037, args.compute_cost, args.rollout_cost_threshold, precision)
        sequence = roots[result['root']]
        result.update(stop_rule=args.compute_stop_rule, rollout_version=ROLLOUT_VERSION,
                      compute_sequence=sequence, origin=origins[result['root']],
                      refinement=refinement, representer_count=len(support),
                      elapsed_s=time.monotonic()-started, search_error_in_interval=False,
                      approximation='dynamic finite support, fixed policy, no future compute')
        emit('rollout_decision', **result)
        if result['decision'] == 'compute':
            return sequence, result
    return sequence, result
