"""Learned mixtures of unit-diagonal sequence similarities.

Panel indices only address immutable sequence features; they are not distances.
This adapter is for frozen-pool diagnostics, not continuous sequence search.
"""
import gpytorch
import torch


class PanelSimilarity(gpytorch.kernels.Kernel):
    def __init__(self, gram, radial=False, matern=False, mask=None):
        super().__init__(active_dims=(0,))
        self.register_buffer("gram", torch.as_tensor(gram, dtype=torch.float64))
        self.radial = radial
        self.matern = matern
        self.register_buffer("mask", None if mask is None else torch.as_tensor(mask, dtype=torch.float64))
        if radial:
            self.register_parameter("raw_bandwidth", torch.nn.Parameter(torch.tensor(0., dtype=torch.float64)))

    def forward(self, x1, x2, diag=False, **params):
        a, b = x1[..., 0].long(), x2[..., 0].long()
        v = self.gram[a, b] if diag else self.gram[a.unsqueeze(-1), b.unsqueeze(-2)]
        if self.radial:
            # gram contains squared Euclidean distances, scaled using training
            # features only. Exponentiated distances are PSD by construction.
            length = torch.nn.functional.softplus(self.raw_bandwidth) + 1e-4
            if self.matern:
                r = (5*v.clamp_min(1e-30)).sqrt()/length
                value = (1+r+r.square()/3)*torch.exp(-r)
            else:
                value = torch.exp(-v.clamp_min(0) / (2 * length.square()))
            if self.mask is not None:
                value = value * (self.mask[a,b] if diag else self.mask[a.unsqueeze(-1),b.unsqueeze(-2)])
            return value
        return v


class LearnedMixture(gpytorch.kernels.Kernel):
    """Convex kernel sum; output scales belong to ChannelCovariance only."""
    def __init__(self, kernels, names):
        super().__init__()
        if not kernels or len(kernels) != len(names):
            raise ValueError("provide one name per kernel")
        self.parts = torch.nn.ModuleList(kernels)
        self.names = tuple(names)
        self.logits = torch.nn.Parameter(torch.zeros(len(kernels), dtype=torch.float64))

    def forward(self, x1, x2, diag=False, **params):
        return sum(w * k(x1, x2, diag=diag) for w, k in zip(self.logits.softmax(0), self.parts))

    def weights(self):
        return dict(zip(self.names, self.logits.softmax(0).detach().tolist()))


class ScaledProduct(gpytorch.kernels.Kernel):
    """Product of (1-g)+g*k, g in (0,1); PSD by closure under sum/product.

    Fractional powers of arbitrary kernels are deliberately NOT used: PSD is
    not guaranteed. Unit diagonals separate these gates from output amplitudes.
    """
    def __init__(self, kernels, names):
        super().__init__()
        self.parts = torch.nn.ModuleList(kernels)
        self.names = tuple(names)
        self.logits = torch.nn.Parameter(torch.zeros(len(kernels), dtype=torch.float64))

    def forward(self, x1, x2, diag=False, **params):
        result = 1.
        for g,k in zip(self.logits.sigmoid(),self.parts):
            value=k(x1,x2,diag=diag)
            if hasattr(value,"to_dense"):value=value.to_dense()
            result = result * ((1-g)+g*value)
        return result

    def weights(self):
        return dict(zip(self.names, self.logits.sigmoid().detach().tolist()))


class IntegerPower(gpytorch.kernels.Kernel):
    """Schur integer power; shared base parameters define one sequence family."""
    def __init__(self, base, power):
        super().__init__()
        if not isinstance(power, int) or power < 1:
            raise ValueError("kernel powers must be positive integers")
        self.base = base
        self.power = power

    def forward(self, x1, x2, diag=False, **params):
        value = self.base(x1, x2, diag=diag)
        if hasattr(value, "to_dense"):
            value = value.to_dense()
        return value.pow(self.power)
