"""Discrete search over whole batches; no evaluator or Agent inside rollouts."""
import multiprocessing as mp
import time

import numpy as np

from tasks.minibinder.bo.policies import portfolio as p

from tasks.minibinder.bo.settings import ExperimentSettings, resolve
from tasks.minibinder.core.schedule import FAST, SLOTS

VERSION = 'research-batch-exchange-v1'


def capacity(support, seen, number, channel, quota=SLOTS, settings=None):
    if len(support) != len(set(support)):
        raise ValueError('candidate pool contains duplicate sequences')
    settings = settings or ExperimentSettings(rounds=tuple((a, quota) for a, _ in ExperimentSettings().rounds))
    needs = {1: 0, 2: 0}
    for assay, count in settings.rounds[number-1:]:
        needs[1 if assay == FAST else 2] += count
    needs[channel] = max(needs.get(channel, 0), settings.quota(number, channel))
    missing = {c: count-sum(s not in seen[c] for s in support)
               for c, count in needs.items() if sum(s not in seen[c] for s in support) < count}
    if missing:
        raise ValueError(f'research pool needs replenishment, missing eligible counts: {missing}')


def optimize(problem, actions, *, seed, deadline, screen_paths=16, confirm_paths=100,
             max_batches=32, generations=4, neighbors=8, publish=lambda record: None,
             value_function=None, draw_function=None, one_step=False):
    """Common random worlds during search; one independent confirmation, no re-picking."""
    if min(screen_paths, confirm_paths) < 2 or max_batches < len(actions):
        raise ValueError('invalid whole-batch search budget')
    n, channel = problem['size'], problem['channel']
    values = value_function or p.values
    worlds = draw_function or p.worlds
    denominator = problem['recommendation_quota'] if one_step else problem.get('settings', ExperimentSettings()).purified_slots
    baseline = next(iter(actions))
    original = list(actions[baseline])
    fallback = dict(version=VERSION, selected_policy=baseline, selected_indices=original,
                    mean_gain_hits=None, paired_se_hits=None, interval95_hits=None,
                    confirmed=False, decision='time_protection_unconfirmed', search=[])
    publish(fallback)
    if channel == 2 and problem['number'] == len(problem.get('settings', ExperimentSettings()).rounds):
        return dict(fallback, decision='terminal_probability', confirmed=True, fantasy='none')
    rng = np.random.default_rng(seed)
    draws = worlds(problem, screen_paths, seed)
    # Reserve a quarter of the remaining wall clock for independent confirmation.
    search_deadline = time.monotonic()+.75*max(0., deadline-time.monotonic())
    reference_name = 'no_compute' if channel == 0 and not one_step else baseline
    reference = None if channel == 0 and not one_step else original
    reference_values = np.asarray(values(problem, {reference_name: reference}, draws, deadline)[reference_name])
    evaluated, records = {}, []

    def evaluate(name, batch):
        key = tuple(sorted(batch))
        if key not in evaluated:
            result = np.asarray(values(problem, {name: list(key)}, draws, deadline)[name])
            gain = p.summary(result-reference_values, denominator)
            evaluated[key] = (name, gain['mean_gain_hits'])
            records.append(dict(name=name, indices=list(key), **gain))
        return evaluated[key][1]

    for name, batch in actions.items():
        evaluate(name, batch)
    offset = {0: 2*n, 1: 0, 2: n}[channel]
    variance = np.diag(problem['covariance'])[offset:offset+n]
    priority = p.priority(problem['mean'][offset:offset+n], variance,
                          'positivity' if channel == 1 else 'ucb')
    eligible = [i for i in range(n) if i not in problem.get('blocked', ())]
    ranking = sorted(eligible, key=lambda i: (-priority[i], i))
    # Diversity is kernel distance, not an invented scaffold label.
    block = problem['covariance'][offset:offset+n, offset:offset+n]
    corr = block/np.sqrt(np.maximum(variance[:, None]*variance[None, :], 1e-20))
    for generation in range(generations):
        starts = sorted(evaluated, key=lambda k: -evaluated[k][1])[:4]
        for neighbor in range(neighbors):
            if len(evaluated) >= max_batches or time.monotonic() >= search_deadline:
                break
            parent = starts[neighbor % len(starts)]
            outside = [i for i in eligible if i not in parent]
            count = min(1 if neighbor % 2 == 0 else 4, len(outside), len(parent))
            if not count:
                continue
            remove = set(rng.choice(parent, count, replace=False).tolist())
            retained = [i for i in parent if i not in remove]
            ranked = [i for i in ranking if i in outside]
            diverse = sorted(outside, key=lambda i: (float(np.max(np.abs(corr[i, retained]))) if retained else 0, i))
            sources = ranked if neighbor % 3 == 0 else diverse if neighbor % 3 == 1 else rng.permutation(outside).tolist()
            # Vary the top neighborhood so repeated starts don't generate identical swaps.
            insert = rng.choice(sources[:max(count, min(16, len(sources)))], count, replace=False).tolist()
            evaluate(f'exchange_{generation}_{neighbor}', retained+insert)
        if len(evaluated) >= max_batches:
            break
    winner = max(evaluated, key=lambda k: evaluated[k][1])
    name = evaluated[winner][0]
    confirmation_seed = seed+10000019
    confirmation = values(problem, {'reference': reference, 'winner': list(winner)},
                          worlds(problem, confirm_paths, confirmation_seed), deadline)
    gain = p.summary(np.asarray(confirmation['winner'])-np.asarray(confirmation['reference']), denominator)
    # C remains an advisory result even when its expected gain is zero/negative.
    use_winner = (channel == 0 and not one_step) or gain['mean_gain_hits'] > 0
    result = dict(fallback, **gain, selected_policy=name if use_winner else baseline,
                  selected_indices=list(winner) if use_winner else original,
                  confirmed=True, decision='advisory' if channel == 0 and not one_step else 'replace_baseline' if use_winner else 'keep_baseline',
                  search=records, confirmation_seed=confirmation_seed, screen_seed=seed,
                  confirmation_winner=list(winner), screen_paths=screen_paths)
    result['selected_gain_hits'] = gain['mean_gain_hits'] if use_winner else 0.
    publish(result)
    return result


def decide(context, args, *, deadline_seconds=60, publish=lambda record: None):
    if getattr(args, 'bo_acquisition_horizon', 'remaining_rounds') == 'one_step':
        from .one_step import decide as one_step_decide
        return one_step_decide(context, args, deadline_seconds=deadline_seconds, publish=publish)
    started = time.monotonic()
    support = list(context.representers or context.candidates)
    if set(support) != set(context.candidates):
        raise ValueError('v1 requires the frozen research candidates as common rollout support')
    settings = context.settings or resolve(args)
    args.experiment_settings = settings
    capacity(support, context.seen, context.round, context.channel, settings=settings)
    problem, support, actions, records, timing = p.prepare(context.posterior, context.representation,
        list(context.sequences), context.seen, context.round, context.channel, args, context.seed, support=support)
    problem['blocked'] = {i for i, s in enumerate(support) if s in context.seen[context.channel]}

    def deliver(record):
        publish(dict(record, support=support, selected_sequences=[support[i] for i in record['selected_indices']],
                     proposals=records, elapsed_s=time.monotonic()-started))
    if getattr(args, 'bo_batch_optimizer', 'local_search') == 'portfolio':
        # Same confirmation protocol and C advisory semantics, but no exchange neighbors.
        generations = 0
    else:
        generations = 4
    result = optimize(problem, actions, seed=context.seed+333, deadline=started+deadline_seconds,
                      generations=generations, confirm_paths=settings.oracle_count, publish=deliver)
    result.update(support=support, selected_sequences=[support[i] for i in result['selected_indices']],
                  proposals=records, elapsed_s=time.monotonic()-started, **timing)
    return result


def _child(connection, context, args, seconds):
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            result = decide(context, args, deadline_seconds=seconds,
                            publish=lambda r: connection.send(('progress', r)))
        connection.send(('done', result))
    except TimeoutError:
        connection.send(('timeout', None))
    except BaseException as exc:
        connection.send(('error', type(exc).__name__+': '+str(exc)))
    finally:
        connection.close()


def bounded_decide(context, args, seconds=None):
    """Deadline includes process setup. Keep a baseline/confirmed result across timeout."""
    from types import SimpleNamespace
    seconds = getattr(args, 'bo_decision_timeout', 60) if seconds is None else seconds
    safe = SimpleNamespace(bo_mf_quadrature=args.bo_mf_quadrature,
                           bo_acquisition_horizon=getattr(args, 'bo_acquisition_horizon', 'remaining_rounds'),
                           bo_batch_optimizer=getattr(args, 'bo_batch_optimizer', 'local_search'),
                           experiment_settings=context.settings or resolve(args))
    started = time.monotonic()
    ctx = mp.get_context('spawn')
    receive, send = ctx.Pipe(duplex=False)
    process = ctx.Process(target=_child, args=(send, context, safe, seconds))
    latest = None
    process.start()
    send.close()
    try:
        while receive.poll(max(0, seconds-(time.monotonic()-started))):
            try:
                kind, value = receive.recv()
            except EOFError:
                raise RuntimeError('batch optimizer exited without a final result')
            if kind == 'error':
                raise ArithmeticError(value)
            if kind in ('progress', 'done'):
                latest = value
            if kind == 'done':
                return value
            if kind == 'timeout' or time.monotonic()-started >= seconds:
                break
        if latest is None:
            raise TimeoutError('batch preparation timed out before a valid baseline was available')
        return dict(latest, time_protection=True, total_elapsed_s=time.monotonic()-started)
    finally:
        receive.close()
        process.join(timeout=.02)
        if process.is_alive():
            process.terminate()
            process.join(timeout=2)
        if process.is_alive():
            process.kill()
            process.join()
