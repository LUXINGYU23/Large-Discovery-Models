"""Prior means in raw compute / probit latent / absolute pKd units."""
import math
from statistics import NormalDist


def probit_prior_mean(probability, latent_variance=1.):
    """Invert E[Phi(f)] = Phi(mean / sqrt(1 + variance))."""
    if not math.isfinite(probability) or not 0 < probability < 1:
        raise ValueError('prior binding probability must lie strictly between 0 and 1')
    if not math.isfinite(latent_variance) or latent_variance < 0:
        raise ValueError('prior latent variance must be finite and nonnegative')
    return math.sqrt(1+latent_variance)*NormalDist().inv_cdf(probability)


def sequence_prior_means(args):
    # Each ICM/LMC component starts with variance 1/Q, so the total is one.
    return [.5,probit_prior_mean(getattr(args,'bo_prior_binding_probability',.1)),args.bo_prior_pkd]


def sequence_prior_metadata(args):
    return dict(prior_binding_probability=getattr(args,'bo_prior_binding_probability',.1),
                prior_binding_latent_variance=1.,prior_channel_means=sequence_prior_means(args),
                prior_mean_version='marginal-probit-probability-v1')
