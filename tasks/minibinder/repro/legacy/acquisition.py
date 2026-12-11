"""Fixed-assay batch selection using the mixed GP's latent posterior."""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import expit

from tasks.minibinder.bo.modeling.observations import COMPUTE, PKD_CENTER
from tasks.minibinder.core.schedule import FAST, AFFINITY

NODES, WEIGHTS = hermgauss(16)
WEIGHTS /= np.sqrt(np.pi)


def binary_fantasies(mean, variance):
    """Predictive positive probability and two moment-matched mean shifts."""
    shift = np.sqrt(2 * variance[:, None]) * NODES
    latent = mean[:, None] + shift
    positive, negative = expit(latent), expit(-latent)
    probability = positive @ WEIGHTS
    p_negative = negative @ WEIGHTS
    yes = ((positive * shift) @ WEIGHTS) / np.maximum(probability, 1e-15)
    no = ((negative * shift) @ WEIGHTS) / np.maximum(p_negative, 1e-15)
    return probability, yes, no


def top_mean(values, count):
    return np.partition(values, -count, axis=-1)[..., -count:].mean(axis=-1)


@dataclass(frozen=True)
class BatchDecision:
    index: int
    score: float
    mean: float
    std: float


def plan_batch(gp, sequences, assay, quota, *, policy, beta=1.0, anchors=(), anchor_quota=0, families=(),
               fantasy_group=1):
    """Construct a batch against a frozen posterior; fantasies affect only a local covariance copy."""
    if not 1 <= quota <= len(sequences):
        raise ValueError("batch quota must fit the candidate pool")
    if fantasy_group < 1:
        raise ValueError("fantasy group must be positive")
    kg = policy == "kg" and assay == FAST
    if kg and (not 1 <= anchor_quota <= len(anchors) or set(sequences) & set(anchors)):
        raise ValueError("upper-fidelity anchors must be disjoint and cover the affinity quota")

    count = len(sequences)
    queries = [(sequence, assay) for sequence in sequences]
    if kg:
        queries.extend((x, AFFINITY) for x in anchors)
    means, covariance = gp.joint(queries)
    pending = np.ones(count, dtype=bool)
    groups = families or tuple(sequences)
    group_counts = dict.fromkeys(groups, 0)
    decisions = []
    group = []
    for step in range(quota):
        variance = np.maximum(covariance.diagonal()[:count], 0)
        std = np.sqrt(variance)
        if assay == FAST:
            report_mean, yes, no = binary_fantasies(means[:count], variance)
            if kg:
                cross = covariance[:count, count:] / np.maximum(variance[:, None], 1e-12)
                reference = means[count:]
                up = top_mean(reference + cross * yes[:, None], anchor_quota)
                down = top_mean(reference + cross * no[:, None], anchor_quota)
                scores = np.maximum(report_mean * up + (1 - report_mean) * down - top_mean(reference, anchor_quota), 0)
            elif policy == "positivity":
                scores = report_mean
            else:
                scores = means[:count] + beta * std
        else:
            report_mean = means[:count] + (PKD_CENTER if assay == AFFINITY else 0.0)
            scores = means[:count] if policy == "mean" else means[:count] + beta * std
        best = max(scores[pending])
        tied = np.flatnonzero(pending & (scores >= best - 1e-12))
        chosen = min(tied, key=lambda i: group_counts[groups[i]])
        pending[chosen] = False
        group_counts[groups[chosen]] += 1
        decisions.append(BatchDecision(int(chosen), float(scores[chosen]), float(report_mean[chosen]), float(std[chosen])))

        group.append(chosen)
        if len(group) < fantasy_group or step == quota - 1 or policy == "mean":
            continue
        if assay != FAST:
            columns = covariance[:, group]
            noise = gp.compute_noise if assay == COMPUTE else gp.affinity_noise
            within = covariance[np.ix_(group, group)] + np.eye(len(group)) * noise ** 2
            covariance -= columns @ np.linalg.solve(within, columns.T)
        else:
            # Moment-match each Bernoulli fantasy, using the group's frozen posterior for ranking.
            for index in group:
                v = max(covariance[index, index], 0)
                p, yes, no = binary_fantasies(means[index:index + 1], np.array([v]))
                factor = p[0] * (1 - p[0]) * ((yes[0] - no[0]) / max(v, 1e-12)) ** 2
                column = covariance[:, index].copy()
                covariance -= factor * np.outer(column, column)
        group.clear()
    return decisions
