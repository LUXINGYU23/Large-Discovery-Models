"""Prior means in raw compute / probit latent / absolute pKd units."""
import math
from statistics import NormalDist

DEFAULT_PRIOR_BINDING_PROBABILITY = 0.05
DEFAULT_PRIOR_PKD = 5.5
PRIOR_COMPUTE_MEAN = 0.5
PRIOR_LATENT_VARIANCE = 1.0


def _setting(args, name, default):
    value = getattr(args, name, None)
    return default if value is None else value


def probit_prior_mean(probability, latent_variance=PRIOR_LATENT_VARIANCE):
    """Invert E[Phi(f)] = Phi(mean / sqrt(1 + variance))."""
    if not math.isfinite(probability) or not 0 < probability < 1:
        raise ValueError('prior binding probability must lie strictly between 0 and 1')
    if not math.isfinite(latent_variance) or latent_variance < 0:
        raise ValueError('prior latent variance must be finite and nonnegative')
    return math.sqrt(1+latent_variance)*NormalDist().inv_cdf(probability)


def sequence_prior_means(args):
    # Each ICM/LMC component starts with variance 1/Q, so the total is one.
    probability = _setting(args, 'bo_prior_binding_probability', DEFAULT_PRIOR_BINDING_PROBABILITY)
    pkd = _setting(args, 'bo_prior_pkd', DEFAULT_PRIOR_PKD)
    if not math.isfinite(pkd):
        raise ValueError('prior pKd must be finite')
    return [compute_prior_mean(args), probit_prior_mean(probability), pkd]


def compute_prior_mean(args):
    from tasks.minibinder.compute_protocol import protocol, AFFINITY
    value = getattr(args, 'bo_prior_compute_mean', None)
    if value is None:
        if protocol(args) == AFFINITY:
            raise ValueError('--bo-prior-compute-mean is required in pKd units for esmfold2_prodigy')
        return PRIOR_COMPUTE_MEAN
    if not math.isfinite(value):
        raise ValueError('C prior mean must be finite')
    return value


def sequence_prior_metadata(args):
    return dict(prior_binding_probability=_setting(args, 'bo_prior_binding_probability', DEFAULT_PRIOR_BINDING_PROBABILITY),
                prior_binding_latent_variance=PRIOR_LATENT_VARIANCE,prior_channel_means=sequence_prior_means(args),
                prior_mean_version='marginal-probit-probability-v1')
