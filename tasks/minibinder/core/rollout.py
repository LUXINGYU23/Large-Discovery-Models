"""Offline paired policy rollouts. No evaluator, Hub client or hidden oracle.

One joint latent draw supplies both arms' terminal utilities and noisy reports.
Only reports reach the policy. Gaussian conditioning is exact; probit/censored
conditioning uses sequential assumed-density filtering (moment matching).
"""
from dataclasses import dataclass
import math
import time

import numpy as np
from scipy.special import ndtr, log_ndtr
from scipy.stats import truncnorm

UTILITY_VERSION = 'purified-three-round-hits-v1'
UTILITIES = ('best_pkd', 'purified_hit_fraction')


def report_moments(mean, variance, kind, value=None, lower=-np.inf, upper=np.inf, noise=.2):
    """Moments of the noisy Gaussian readout given its reported event."""
    if kind == 'binary':
        if value not in (0, 1):
            raise ValueError('binary report must be 0 or 1')
        total = variance + 1.
        sign = 2 * value - 1
        z = sign * mean / math.sqrt(total)
        ratio = math.exp(-.5*z*z-.5*math.log(2*math.pi)-float(log_ndtr(z)))
        return mean + sign*math.sqrt(total)*ratio, total*(1-ratio*(ratio+z)), total
    total = variance + noise**2
    if kind == 'exact':
        if value is None or not math.isfinite(value):
            raise ValueError('finite exact report required')
        return value, 0., total
    if kind != 'interval' or not lower < upper:
        raise ValueError('invalid report interval')
    sd = math.sqrt(total)
    a, b = (lower-mean)/sd, (upper-mean)/sd
    m, v = truncnorm.stats(a, b, moments='mv')
    return mean+sd*float(m), total*float(v), total


class GaussianState:
    """Lazy rank-one downdates avoid a dense covariance copy per observation."""
    def __init__(self, mean, covariance, capacity=256):
        self.mean = np.asarray(mean, dtype=float).copy()
        self.base = np.asarray(covariance, dtype=float)
        self.variance = np.diag(self.base).copy()
        self.factors = np.empty((len(mean), capacity))
        self.used = 0

    def clone(self):
        other = GaussianState(self.mean, self.base, self.factors.shape[1])
        other.variance = self.variance.copy()
        other.used = self.used
        other.factors[:, :self.used] = self.factors[:, :self.used]
        return other

    def column(self, i):
        u = self.factors[:, :self.used]
        return self.base[:, i] - u @ u[i]

    def condition(self, i, kind='exact', value=None, lower=-np.inf, upper=np.inf, noise=.2):
        mu, var = self.mean[i], max(float(self.variance[i]), 0.)
        m, v, total = report_moments(mu, var, kind, value, lower, upper, noise)
        if not np.isfinite([m, v, total]).all() or total <= 0 or v < -1e-8 or v > total+1e-8:
            raise ArithmeticError('invalid conditional moments')
        cross = self.column(i)
        self.mean += cross*((m-mu)/total)
        factor = cross*math.sqrt(max(0., 1-v/total)/total)
        if self.used == self.factors.shape[1]:
            self.factors = np.pad(self.factors, ((0, 0), (0, 128)))
        self.factors[:, self.used] = factor
        self.used += 1
        self.variance -= factor**2
        if self.variance.min() < -1e-7:
            raise ArithmeticError('posterior covariance lost positive semidefiniteness')
        self.variance = self.variance.clip(0)


def select_batch(state, size, channel, quota, excluded=(), *, final=False, group=4,
                 final_policy='mean', hit_pkd=7., pessimistic_quantile=.1, target_sd=.2):
    """Same probability/UCB/mean and group-believer policy as WetAcquisition."""
    if channel not in (1, 2) or quota > size-len(set(excluded)):
        raise ValueError('not enough eligible candidates for scheduled quota')
    temporary = state.clone()
    blocked = set(excluded)
    chosen = []
    offset = (channel-1)*size
    if final and channel == 2 and final_policy == 'pessimistic_hit':
        group = 1
    for _ in range(0, quota, group):
        mu = temporary.mean[offset:offset+size]
        var = temporary.variance[offset:offset+size]
        scores = ndtr(mu/np.sqrt(1+var)) if channel == 1 else mu.copy() if final else mu+np.sqrt(var)
        if final and channel == 2 and final_policy != 'mean':
            scores = ndtr((mu-hit_pkd)/np.sqrt(np.maximum(var, 1e-12)))
        scores = scores.copy()
        if blocked:
            scores[list(blocked)] = -np.inf
        batch = np.argsort(-scores, kind='stable')[:min(group, quota-len(chosen))]
        # Freeze each group's fantasies against the same pre-group posterior.
        for j in batch:
            i = offset+int(j)
            if final and channel == 2 and final_policy == 'hit_probability':
                continue
            if final and channel == 2 and final_policy == 'pessimistic_hit':
                from statistics import NormalDist
                value = temporary.mean[i]+NormalDist().inv_cdf(pessimistic_quantile)*math.sqrt(
                    temporary.variance[i]+target_sd**2)
                temporary.condition(i, value=value, noise=target_sd)
                continue
            if channel == 1:
                p = np.clip(ndtr(state.mean[i]), 1e-8, 1-1e-8)
                phi2 = math.exp(-state.mean[i]**2)/(2*math.pi)
                noise = math.sqrt(max(1e-8, p*(1-p)/max(phi2, 1e-12)))
            else:
                noise = .25  # Existing WetAcquisition grouping convention.
            temporary.condition(i, value=temporary.mean[i], noise=noise)
        chosen.extend(map(int, batch)); blocked.update(map(int, batch))
    return chosen


def trajectory(state, truth, noise, size, start_round, *, quota=32, group=4,
               seen=None, remaining=True, bounds=(5.5, 8.5), final_policy='mean',
               hit_pkd=7., pessimistic_quantile=.1, target_sd=.2, first_batch=None):
    """truth is inaccessible to selection: only sampled reports update state."""
    seen = {c:set((seen or {}).get(c, ())) for c in (1, 2)}
    rounds, chosen_all, purified_lists = [], set(), {}
    for number in range(start_round, 7 if remaining else start_round+1):
        channel = 1 if number <= 3 else 2
        chosen = (list(first_batch) if number == start_round and first_batch is not None else
                  select_batch(state, size, channel, quota, seen[channel], final=number == 6, group=group,
                             final_policy=final_policy, hit_pkd=hit_pkd,
                             pessimistic_quantile=pessimistic_quantile, target_sd=target_sd))
        if first_batch is not None and number == start_round and (
                len(chosen) != quota or len(set(chosen)) != quota or set(chosen) & seen[channel]):
            raise ValueError('invalid frozen rollout batch')
        if any(i < 0 or i >= size for i in chosen):
            raise ValueError('rollout candidate outside common support')
        seen[channel].update(chosen); chosen_all.update(chosen)
        rounds.append(chosen)
        if channel == 2:
            purified_lists[str(number)] = chosen
        if not remaining or number == 6:
            break
        # Receipt ordering is fixed. This matters for non-Gaussian ADF.
        for j in sorted(chosen):
            i = (channel-1)*size+j
            if channel == 1:
                state.condition(i, 'binary', value=int(truth[i]+noise[number-1, j] > 0))
            else:
                readout = truth[i]+.2*noise[number-1, j]
                if readout < bounds[0]:
                    state.condition(i, 'interval', upper=bounds[0])
                elif readout > bounds[1]:
                    state.condition(i, 'interval', lower=bounds[1])
                else:
                    state.condition(i, value=readout)
    # Used solely by the evaluator after all selection decisions.
    hits = {r: int(np.count_nonzero(truth[size+np.asarray(ids)] >= hit_pkd))
            for r, ids in purified_lists.items()}
    return {'next_batch':float(np.max(truth[size+np.array(rounds[0])])),
            'remaining_rounds':float(np.max(truth[size+np.array(sorted(chosen_all))])),
            'purified_hit_fraction':sum(hits.values())/(3*quota),
            'purified_hits_by_round':hits, 'purified_lists':purified_lists, 'lists':rounds}


@dataclass
class RolloutProblem:
    # Ordering: all B sites, all Q sites, C queries (one per root).
    mean: np.ndarray
    covariance: np.ndarray
    size: int
    root_count: int
    start_round: int = 1
    quota: int = 32
    group: int = 4
    seen: dict | None = None
    final_policy: str = 'mean'
    hit_pkd: float = 7.
    pessimistic_quantile: float = .1
    target_sd: float = .2
    utility: str = 'best_pkd'

    def __post_init__(self):
        if self.utility not in UTILITIES:
            raise ValueError('unknown rollout utility')
        self.mean = np.asarray(self.mean, dtype=float)
        self.covariance = np.asarray(self.covariance, dtype=float)
        n = 2*self.size+self.root_count
        if len(self.mean) != n or self.covariance.shape != (n, n) or not 1 <= self.start_round <= 6:
            raise ValueError('invalid rollout dimensions/round')
        if not np.isfinite(self.mean).all() or not np.isfinite(self.covariance).all():
            raise ValueError('nonfinite posterior')
        # Joint draws preserve correlations across candidates and all channels.
        self.jitter = 0.
        for jitter in (0., 1e-10, 1e-8, 1e-6):
            try:
                self.factor = np.linalg.cholesky(self.covariance+jitter*np.eye(n))
                self.jitter = jitter
                break
            except np.linalg.LinAlgError:
                pass
        else:
            raise ArithmeticError('invalid joint posterior covariance')

    def evaluate(self, paths, seed, roots=None, horizons=('next_batch', 'remaining_rounds'), utilities=None):
        if paths < 2 or not set(horizons) <= {'next_batch', 'remaining_rounds'} or not horizons:
            raise ValueError('invalid rollout sampling settings')
        utilities = tuple(utilities or (self.utility,))
        if not utilities or not set(utilities) <= set(UTILITIES):
            raise ValueError('invalid rollout utilities')
        if 'purified_hit_fraction' in utilities and tuple(horizons) != ('remaining_rounds',):
            raise ValueError('purified_hit_fraction requires remaining_rounds only')
        roots = list(range(self.root_count)) if roots is None else list(roots)
        rng = np.random.default_rng(seed)
        latent = self.mean + rng.standard_normal((paths, len(self.mean))) @ self.factor.T
        readout_noise = rng.standard_normal((paths, 6, self.size))
        compute_noise = rng.standard_normal((paths, self.root_count))
        keys = [(u,h) for u in utilities for h in horizons]
        values = {root:{key:[] for key in keys} for root in roots}
        changes = {root:[] for root in roots}
        round_changes = {root:[] for root in roots}
        base_values = {key:[] for key in keys}
        base_hits = []
        after_hits = {root:[] for root in roots}
        started = time.monotonic()
        for p in range(paths):
            initial = GaussianState(self.mean, self.covariance)
            options = dict(quota=self.quota, group=self.group, seen=self.seen,
                           remaining='remaining_rounds' in horizons, final_policy=self.final_policy,
                           hit_pkd=self.hit_pkd, pessimistic_quantile=self.pessimistic_quantile,
                           target_sd=self.target_sd)
            direct = trajectory(initial.clone(), latent[p], readout_noise[p], self.size, self.start_round, **options)
            base_hits.append(direct['purified_hits_by_round'])
            for u,h in keys:
                base_values[u,h].append(direct[h] if u == 'best_pkd' else direct[u])
            for root in roots:
                updated = initial.clone(); i = 2*self.size+root
                updated.condition(i, value=latent[p, i]+.2*compute_noise[p, root])
                after = trajectory(updated, latent[p], readout_noise[p], self.size, self.start_round, **options)
                after_hits[root].append(after['purified_hits_by_round'])
                for u,h in keys:
                    field = h if u == 'best_pkd' else u
                    values[root][u,h].append(after[field]-direct[field])
                changes[root].append(sum(len(set(a)^set(b))/2 for a,b in zip(after['lists'],direct['lists'])))
                round_changes[root].append({str(self.start_round+j):len(set(a)^set(b))/2
                    for j,(a,b) in enumerate(zip(after['lists'],direct['lists']))})
        records = []
        for root in roots:
            for u,h in keys:
                delta = np.asarray(values[root][u,h]); mean = float(delta.mean())
                se = float(delta.std(ddof=1)/math.sqrt(paths))
                records.append(dict(root=root,horizon=h,utility=u,
                    utility_version=UTILITY_VERSION if u=='purified_hit_fraction' else 'best-latent-all-future-assays-v1',
                    denominator=3*self.quota,hit_pkd=self.hit_pkd,
                    unit='fraction_of_planned_purified' if u == 'purified_hit_fraction' else 'pKd',
                    counts_scope='future_unfrozen_purified_lists; past fixed contribution cancels',
                    direct_hits_by_round={r:float(np.mean([v[r] for v in base_hits])) for r in base_hits[0]},
                    compute_hits_by_round={r:float(np.mean([v[r] for v in after_hits[root]])) for r in base_hits[0]},
                    paths=paths,seed=seed,gain=mean,paired_se=se,
                    interval95=[mean-1.96*se,mean+1.96*se], paired_differences=delta.tolist(),
                    direct_value=float(np.mean(base_values[u,h])),compute_value=float(np.mean(base_values[u,h])+mean),
                    mean_list_replacements=float(np.mean(changes[root])),
                    mean_list_replacements_by_round={r:float(np.mean([v[r] for v in round_changes[root]]))
                                                    for r in round_changes[root][0]},
                    sign='positive' if mean>1.96*se else 'negative' if mean < -1.96*se else 'unresolved',
                    elapsed_stage_s=time.monotonic()-started, joint_jitter=self.jitter))
        return records
