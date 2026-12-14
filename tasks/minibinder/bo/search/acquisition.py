"""Scheduled wet-assay heuristics and temporary fantasy batching."""
from tasks.minibinder.bo.settings import DEFAULT_HIT_PKD
import math
import torch
from botorch.acquisition import AcquisitionFunction
from tasks.minibinder.bo.modeling.gp import inputs
class WetAcquisition(AcquisitionFunction):
    def __init__(self, information, channel, *, final=False, pending=(), final_policy='mean',
                 hit_pkd=DEFAULT_HIT_PKD, pessimistic_quantile=.1):
        super().__init__(information.model)
        self.information, self.channel, self.final = information, channel, final
        self.pending = list(pending)
        self.final_policy = final_policy
        self.hit_pkd = hit_pkd
        self.pessimistic_quantile = pessimistic_quantile
        self.target_sd = getattr(information.model, 'target_sd', .2)
        if final_policy not in ('mean', 'hit_probability', 'pessimistic_hit'):
            raise ValueError('unknown final policy')
        if not 0 < pessimistic_quantile < .5 or not math.isfinite(hit_pkd):
            raise ValueError('invalid final policy parameters')

    def moments(self, X):
        query = inputs(X, self.channel, vector=True)
        pending = [] if self.final and self.final_policy == 'hit_probability' else self.pending
        if pending:
            sites = torch.stack([p[0] for p in pending])
            extra = inputs(sites, self.channel, vector=True).expand(*X.shape[:-2], -1, -1)
            mu, cov = self.information.joint(torch.cat((query, extra), -2))
            noise = X.new_tensor([p[1] for p in pending])
            cross = cov[..., :1, 1:]
            variance = cov[..., 0, 0] - (cross @ torch.linalg.solve(
                cov[..., 1:, 1:] + torch.diag(noise), cross.transpose(-1, -2)))[..., 0, 0]
            mean = mu[..., 0]
            if self.final and self.final_policy == 'pessimistic_hit':
                values = X.new_tensor([p[2] for p in pending])
                mean = mean + (cross @ torch.linalg.solve(
                    cov[..., 1:, 1:] + torch.diag(noise), (values-mu[..., 1:]).unsqueeze(-1)))[..., 0, 0]
        else:
            mu, cov = self.information.joint(query)
            mean, variance = mu[..., 0], cov[..., 0, 0]
        return mean, variance.clamp_min(0)

    def forward(self, X):
        mean, variance = self.moments(X)
        if self.channel == 1:
            return torch.special.ndtr(mean / (1 + variance.clamp_min(0)).sqrt())
        if self.final and self.final_policy != 'mean':
            return torch.special.ndtr((mean-self.hit_pkd)/variance.clamp_min(1e-12).sqrt())
        return mean if self.final else mean + variance.clamp_min(1e-12).sqrt()

    def selection_record(self, vector):
        """Raw predictions remain distinct from the temporary fantasy posterior."""
        from statistics import NormalDist
        with torch.no_grad():
            mean, variance = self.moments(vector[None, None])
            original, cov = self.information.joint(inputs(vector[None], self.channel, vector=True))
            raw_var = cov[0, 0].clamp_min(0)
            row = dict(policy=self.final_policy, mean=float(mean[0]), sd=float(variance[0].sqrt()),
                       hit_probability=float(torch.special.ndtr((mean[0]-self.hit_pkd)/variance[0].clamp_min(1e-12).sqrt())),
                       original_mean=float(original[0]), original_sd=float(raw_var.sqrt()),
                       original_hit_probability=float(torch.special.ndtr((original[0]-self.hit_pkd)/raw_var.clamp_min(1e-12).sqrt())),
                       hit_pkd=self.hit_pkd, fantasy_value=None)
            if self.final_policy == 'pessimistic_hit':
                row['fantasy_value'] = float(mean[0]+NormalDist().inv_cdf(self.pessimistic_quantile)*
                                             (variance[0]+self.target_sd**2).sqrt())
            return row

    def fantasy(self, vector):
        if self.final and self.final_policy == 'pessimistic_hit':
            return (vector, self.target_sd**2, self.selection_record(vector)['fantasy_value'])
        return (vector, self.fantasy_noise(vector))

    def fantasy_noise(self, vector):
        if self.channel != 1:
            return .25 ** 2
        with torch.no_grad():
            mean, _ = self.information.joint(inputs(vector[None], self.channel, vector=True))
            p = torch.special.ndtr(mean[0]).clamp(1e-8, 1 - 1e-8)
            phi2 = torch.exp(-mean[0].square()) / (2 * math.pi)
            return float((p * (1 - p) / phi2.clamp_min(1e-12)).clamp_min(1e-8))
