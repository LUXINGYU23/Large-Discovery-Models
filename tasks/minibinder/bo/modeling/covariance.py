"""Identifiable output covariance with exactly frozen unobserved correlations."""
import gpytorch
import torch
from torch.distributions.transforms import CorrCholeskyTransform


COVARIANCE_VERSION = "separated-schur-v2"


class ChannelCovariance(gpytorch.kernels.Kernel):
    """D R D; learn the observed principal block inside its Schur constraint.

    Unobserved rows, including their marginal scales, are constant buffers.
    No post-step projection or overwriting of learned covariance is used.
    """
    def __init__(self, prior, active, *, initial=None, scales=None,
                 epsilon=1e-6, scale_floor=1e-4, active_dims=None):
        super().__init__(active_dims=active_dims)
        prior = torch.as_tensor(prior, dtype=torch.float64)
        if prior.ndim != 2 or prior.shape[0] != prior.shape[1] or not prior.isfinite().all():
            raise ValueError("prior correlation must be a finite square matrix")
        n = len(prior)
        if not 0 < epsilon < 1 or not 0 < scale_floor:
            raise ValueError("invalid covariance stability bounds")
        if (not torch.allclose(prior, prior.T, atol=1e-12, rtol=0)
                or not torch.allclose(prior.diag(), torch.ones(n, dtype=prior.dtype), atol=1e-12, rtol=0)
                or torch.linalg.eigvalsh(prior).min() <= epsilon):
            raise ValueError("prior must have unit diagonal and eigenvalues above epsilon")
        active = sorted(set(active))
        if any(i < 0 or i >= n for i in active):
            raise ValueError("unknown observed channel")
        inactive = [i for i in range(n) if i not in active]
        self.epsilon, self.scale_floor = epsilon, scale_floor
        self.register_buffer("prior", prior)
        self.register_buffer("active", torch.tensor(active, dtype=torch.long))
        self.register_buffer("inactive", torch.tensor(inactive, dtype=torch.long))
        self.register_buffer("selector", torch.eye(n, dtype=prior.dtype)[:, active])
        a = len(active)
        cross = prior[active][:, inactive]
        p = (cross @ torch.linalg.solve(prior[inactive][:, inactive] - epsilon * torch.eye(len(inactive)), cross.T)
             if inactive else prior.new_zeros((a, a)))
        d = 1 - epsilon - p.diag()
        if (d <= 0).any():
            raise ValueError("prior has no feasible observed Schur block")
        self.register_buffer("schur_offset", p + epsilon * torch.eye(a))
        self.register_buffer("schur_scale", d.sqrt())
        initial = prior if initial is None else torch.as_tensor(initial, dtype=prior.dtype)
        if initial.shape != prior.shape or not initial.isfinite().all():
            raise ValueError("invalid covariance warm start")
        if inactive and not torch.allclose(initial[inactive], prior[inactive], atol=1e-10, rtol=0):
            raise ValueError("warm start changes an unobserved prior correlation")
        if a > 1:
            s = (initial[active][:, active] - self.schur_offset) / (self.schur_scale[:, None] * self.schur_scale)
            raw = CorrCholeskyTransform().inv(torch.linalg.cholesky(s))
        else:
            raw = prior.new_empty(0)
        self.raw_correlation = torch.nn.Parameter(raw)
        scales = torch.ones(n, dtype=prior.dtype) if scales is None else torch.as_tensor(scales, dtype=prior.dtype)
        if scales.shape != (n,) or not scales.isfinite().all() or (scales <= scale_floor).any():
            raise ValueError("channel scales must exceed scale_floor")
        self.register_buffer("fixed_scales", scales.clone())
        # Stable inverse softplus.
        delta = scales[active] - scale_floor
        self.raw_scales = torch.nn.Parameter(delta + torch.log(-torch.expm1(-delta)))

    def correlation(self):
        a = len(self.active)
        if not a:
            return self.prior
        factor = (CorrCholeskyTransform()(self.raw_correlation) if a > 1
                  else self.prior.new_ones((1, 1)))
        s = factor @ factor.T
        block = self.schur_offset + self.schur_scale[:, None] * s * self.schur_scale
        original = self.prior[self.active][:, self.active]
        return self.prior + self.selector @ (block - original) @ self.selector.T

    def scales(self):
        learned = torch.nn.functional.softplus(self.raw_scales) + self.scale_floor
        return self.fixed_scales + self.selector @ (learned - self.fixed_scales[self.active])

    @property
    def covar_matrix(self):
        scale = self.scales()
        return scale[:, None] * self.correlation() * scale

    def forward(self, x1, x2, diag=False, **params):
        i, j = x1[..., 0].long(), x2[..., 0].long()
        return self.covar_matrix[i, j] if diag else self.covar_matrix[i.unsqueeze(-1), j.unsqueeze(-2)]

    def diagnostics(self):
        with torch.no_grad():
            r, c = self.correlation(), self.covar_matrix
            return dict(version=COVARIANCE_VERSION, active_channels=self.active.tolist(),
                        scales=self.scales().tolist(), correlation=r.tolist(),
                        min_correlation_eigenvalue=float(torch.linalg.eigvalsh(r).min()),
                        min_covariance_eigenvalue=float(torch.linalg.eigvalsh(c).min()),
                        correlation_floor=self.epsilon, scale_floor=self.scale_floor)


class UnitDiagonalKernel(gpytorch.kernels.Kernel):
    """Normalize hard and relaxed sequence kernels without adding an amplitude."""
    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, x1, x2, diag=False, **params):
        a = self.base(x1, x1, diag=True).clamp_min(1e-15)
        b = self.base(x2, x2, diag=True).clamp_min(1e-15)
        denominator = (a * b).sqrt() if diag else (a.unsqueeze(-1) * b.unsqueeze(-2)).sqrt()
        value = self.base(x1, x2, diag=diag)
        return (value.to_dense() if hasattr(value, "to_dense") else value) / denominator
