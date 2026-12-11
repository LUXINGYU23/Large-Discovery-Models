"""Gaussian and mixed-report moment conditioning, shared by rollout policies."""
import math
import numpy as np
from scipy.special import log_ndtr
from scipy.stats import truncnorm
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
