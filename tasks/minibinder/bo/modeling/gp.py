"""Learned variational ICM/LMC with Gaussian, Bernoulli and censored readouts."""

import math
import time

import gpytorch
import torch
from gpytorch.variational import CholeskyVariationalDistribution, VariationalStrategy
from tasks.minibinder.bo.modeling.covariance import ChannelCovariance, UnitDiagonalKernel, COVARIANCE_VERSION


from tasks.minibinder.bo.channels import COMPUTE as COMPUTE, BINARY as BINARY, TARGET as TARGET
DTYPE = torch.float64


def inputs(x, channel, *, vector=False):
    if vector:
        tags = torch.as_tensor(channel, dtype=x.dtype, device=x.device).expand(x.shape[:-1])
        return torch.cat((x, tags.unsqueeze(-1)), dim=-1)
    return torch.stack((x, torch.full_like(x, channel)), dim=-1)


class NumericGP(gpytorch.models.ApproximateGP):
    def __init__(self, components=1, initial_corr=0.1, *, base_kernels=None, inducing_sites=None, channel_means=None,
                 num_channels=3, active_channels=None, prior_matrix=None, development_gp=None,
                 observed_positions=None, variational_mean_init_std=0):
        if components < 1 or num_channels < 1:
            raise ValueError("invalid component/channel count")
        if base_kernels is not None and len(base_kernels) != components:
            raise ValueError("expected one input kernel per component")
        grid = torch.linspace(0, 1, 12, dtype=DTYPE) if inducing_sites is None else inducing_sites
        active_channels = list(range(num_channels)) if active_channels is None else sorted(set(active_channels))
        # An unused placeholder satisfies VariationalStrategy's shape contract in
        # the no-data case. __call__ returns the exact prior in that case.
        if observed_positions is not None:
            if inducing_sites is not None:
                raise ValueError("observed_positions and inducing_sites are mutually exclusive")
            inducing = torch.as_tensor(observed_positions, dtype=DTYPE)
            if (inducing.ndim != 2 or inducing.shape[1] < 2 or not len(inducing)
                    or not inducing.isfinite().all()
                    or any(int(c) != c or int(c) not in active_channels for c in inducing[:, -1].tolist())):
                raise ValueError("observed positions require valid active-channel tags")
            inducing = torch.unique(inducing, dim=0)
        else:
            inducing = torch.cat([inputs(grid, channel, vector=grid.ndim == 2) for channel in (active_channels or [0])])
        distribution = CholeskyVariationalDistribution(len(inducing), mean_init_std=variational_mean_init_std)
        super().__init__(VariationalStrategy(self, inducing, distribution, learn_inducing_locations=False, jitter_val=1e-6))
        self.active_channels = active_channels
        self.num_channels = num_channels
        self.register_buffer("channel_means", torch.tensor(channel_means if channel_means is not None else [0.] * num_channels, dtype=DTYPE))
        if len(self.channel_means) != num_channels:
            raise ValueError("one mean is required per channel")
        self.kernels = torch.nn.ModuleList()
        self.channels = torch.nn.ModuleList()
        for q in range(components):
            if base_kernels is None:
                kernel = gpytorch.kernels.RBFKernel(active_dims=(0,)).double()
                kernel.lengthscale = 0.22 / (q + 1)
            else:
                kernel = base_kernels[q]
            matrix = torch.full((num_channels, num_channels), initial_corr, dtype=DTYPE)
            matrix.fill_diagonal_(1)
            if prior_matrix is not None:
                matrix = torch.as_tensor(prior_matrix, dtype=DTYPE)
                if matrix.shape != (num_channels, num_channels):
                    raise ValueError("prior matrix must match registered channels")
            previous = development_gp.channels[q] if development_gp is not None else None
            if previous is not None and not isinstance(previous, ChannelCovariance):
                raise ValueError("legacy covariance cannot be warm loaded; refit public history")
            channels = ChannelCovariance(matrix, active_channels,
                initial=previous.correlation().detach() if previous is not None else None,
                scales=previous.scales().detach() if previous is not None else torch.full((num_channels,), 1/math.sqrt(components)),
                active_dims=(inducing.shape[-1] - 1,)).double()
            self.kernels.append(UnitDiagonalKernel(kernel))
            self.channels.append(channels)
        if development_gp is not None:
            self.kernels.load_state_dict(development_gp.kernels.state_dict())
        self.double()

    def __call__(self, inputs, prior=False, **kwargs):
        if not self.active_channels:
            return self.forward(inputs)
        return super().__call__(inputs, prior=prior, **kwargs)

    def covariance_diagnostics(self):
        return dict(version=COVARIANCE_VERSION, components=[c.diagnostics() for c in self.channels],
                    variational_jitter=self.variational_strategy.jitter_val,
                    inducing_channels=self.active_channels)

    def forward(self, x):
        cov = sum(kernel(x) * channels(x) for kernel, channels in zip(self.kernels, self.channels))
        # A constant prior mean still has a valid zero gradient for L-BFGS.
        mean = self.channel_means[x[..., -1].long()] + 0 * x[..., 0]
        return gpytorch.distributions.MultivariateNormal(mean, cov)

    def correlations(self):
        out = []
        for channels in self.channels:
            matrix = channels.covar_matrix.to_dense().detach()
            std = matrix.diagonal().sqrt()
            out.append((matrix / (std[:, None] * std)).tolist())
        return out


class Readouts(gpytorch.likelihoods.Likelihood):
    """Expected log likelihood for exact, binary, one- or two-sided observations."""

    def __init__(self, compute_sd=0.2, target_sd=0.25, channel_kinds=None):
        super().__init__()
        self.compute_sd = compute_sd
        self.target_sd = target_sd
        self.channel_kinds = channel_kinds or ("gaussian", "binary", "quantitative")
        self.quadrature = gpytorch.utils.quadrature.GaussHermiteQuadrature1D().double()

    def expected_log_prob(self, rows, function_dist, **kwargs):
        # Columns: channel, value, lower, upper. NaN value denotes censoring.
        channel, value, low, high = rows.T
        mean, var = function_dist.mean, function_dist.variance
        result = torch.empty_like(mean)
        binary = torch.zeros_like(channel, dtype=torch.bool)
        quantitative = torch.zeros_like(binary)
        for i, kind in enumerate(self.channel_kinds):
            if kind == "binary": binary |= channel == i
            elif kind == "quantitative": quantitative |= channel == i
        exact = ~binary & value.isfinite()
        sigma = torch.where(quantitative, self.target_sd, self.compute_sd).to(mean)
        result[exact] = -0.5 * ((value[exact] - mean[exact]).square() + var[exact]) / sigma[exact].square()
        result[exact] -= sigma[exact].log() + 0.5 * math.log(2 * math.pi)

        def integrate(mask, fn):
            if mask.any():
                marginals = torch.distributions.Normal(mean[mask], var[mask].sqrt())
                result[mask] = self.quadrature(fn, marginals)

        integrate(binary, lambda f: torch.special.log_ndtr((2 * value[binary] - 1) * f))
        censored = quantitative & value.isnan()
        upper = censored & low.isneginf()
        lower = censored & high.isposinf()
        interval = censored & low.isfinite() & high.isfinite()
        integrate(upper, lambda f: torch.special.log_ndtr((high[upper] - f) / self.target_sd))
        integrate(lower, lambda f: torch.special.log_ndtr((f - low[lower]) / self.target_sd))

        def interval_prob(f):
            a = (low[interval] - f) / self.target_sd
            b = (high[interval] - f) / self.target_sd
            cdf = torch.special.log_ndtr(torch.where(a > 0, -a, b))
            tail = torch.special.log_ndtr(torch.where(a > 0, -b, a))
            return cdf + (-torch.expm1(tail - cdf)).log()

        integrate(interval, interval_prob)
        return result

    def forward(self, *args, **kwargs):
        raise NotImplementedError("Use expected_log_prob with a channel per observation")


def fit(rows, components, steps, initial_corr=0.1, development_gp=None, *, base_kernels=None, inducing_sites=None,
        input_values=None, channel_means=None, target_sd=.25, prior_matrix=None, channel_kinds=None, loss_trace=None,
        full_observed=False, convergence=None):
    kinds = channel_kinds or ("gaussian", "binary", "quantitative")
    if any(k not in {"gaussian", "binary", "quantitative"} for k in kinds):
        raise ValueError("unsupported observation likelihood")
    for row in rows:
        if int(row[1]) != row[1] or not 0 <= int(row[1]) < len(kinds):
            raise ValueError("unknown observation channel")
        kind, value, low, high = kinds[int(row[1])], *row[2:]
        if kind == "binary" and value not in (0, 1):
            raise ValueError("binary observation must be 0 or 1")
        if not math.isfinite(value) and not (kind == "quantitative" and math.isnan(value)
                and low < high and (math.isfinite(low) or math.isfinite(high))):
            raise ValueError("invalid or failed observation cannot train GP")
    positions = None
    if full_observed and rows:
        data = torch.tensor(rows, dtype=DTYPE)
        positions = (inputs(input_values[data[:,0].long()],data[:,1],vector=True)
                     if input_values is not None else data[:,:2])
    gp = NumericGP(components, initial_corr, base_kernels=base_kernels, inducing_sites=inducing_sites,
                   channel_means=channel_means, num_channels=len(kinds), active_channels=[int(r[1]) for r in rows],
                   prior_matrix=prior_matrix, development_gp=development_gp, observed_positions=positions)
    gp.target_sd = float(target_sd)
    started = time.monotonic()
    gp.fit_record = dict(status='prior', steps=0, observed_positions=0, full_observed=full_observed,
                         compute_sd=.2, target_sd=float(target_sd))
    if rows:
        data = torch.tensor(rows, dtype=DTYPE)
        x, observations = data[:, :2], data[:, 1:]
        if input_values is not None:
            x = inputs(input_values[data[:, 0].long()], data[:, 1], vector=True)
        likelihood = Readouts(target_sd=target_sd, channel_kinds=kinds)
        objective = gpytorch.mlls.VariationalELBO(likelihood, gp, num_data=len(rows))
        cfg = convergence or {}
        opt = torch.optim.Adam(gp.parameters(), lr=cfg.get('lr', .035))
        best, best_state, previous, stable = math.inf, None, math.inf, 0
        status = 'max_steps'
        for iteration in range(cfg.get('max_steps', steps)):
            opt.zero_grad()
            loss = -objective(gp(x), observations)
            if not loss.isfinite():
                raise ArithmeticError("non-finite mixed-output ELBO")
            if loss_trace is not None:
                loss_trace.append(float(loss.detach()))
            current = float(loss.detach())
            if current < best:
                best = current
                if convergence:
                    best_state = {k:v.detach().clone() for k,v in gp.state_dict().items()}
            loss.backward()
            if any(p.grad is not None and not p.grad.isfinite().all() for p in gp.parameters()):
                raise ArithmeticError('non-finite mixed-output gradient')
            opt.step()
            if convergence and (iteration+1)%cfg.get('check_every',50)==0:
                improvement = (previous-best)/max(1.,abs(previous)) if math.isfinite(previous) else math.inf
                stable = stable+1 if improvement < cfg.get('rtol',1e-5) else 0
                previous = best
                if iteration+1 >= cfg.get('min_steps',200) and stable >= cfg.get('patience',3):
                    status = 'converged'
                    break
            if convergence and time.monotonic()-started >= cfg.get('timeout_s',300):
                status = 'timeout'
                break
        if best_state is not None:
            gp.load_state_dict(best_state)
        if any(not p.isfinite().all() for p in gp.parameters()):
            raise ArithmeticError('non-finite fitted parameters')
        gp.fit_record.update(status=status,steps=iteration+1,best_negative_elbo=best,
                             observed_positions=len(gp.variational_strategy.inducing_points))
    gp.fit_record['elapsed_s'] = time.monotonic()-started
    gp.eval()
    gp.requires_grad_(False)
    return gp
