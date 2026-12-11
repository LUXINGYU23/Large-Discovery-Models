"""Whole-batch stopping thresholds; no evaluation transport or model fitting."""
import math
import numpy as np


def decision_summary(values, threshold):
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('finite paired estimates required')
    mean = float(values.mean())
    se = float(values.std(ddof=1) / math.sqrt(len(values)))
    lo, hi = mean-1.96*se, mean+1.96*se
    return dict(mean_gain_hits=mean, paired_se_hits=se, interval95_hits=[lo, hi],
                gain_fraction=mean/96, denominator=96, threshold_hits=threshold,
                execute=mean > threshold, uncertain=lo <= threshold <= hi,
                decision='execute' if mean > threshold else 'gain_not_above_threshold',
                unit='additional purified hits per whole C32 batch', paths=len(values))
