"""Full-observation variational inference for small temporal replays only."""
import math
import time

import gpytorch
import torch

from tasks.minibinder.bo.modeling.gp import NumericGP, Readouts
from tasks.minibinder.repro.diagnostics.kernel_factorial import MEANS, PRIOR, KINDS, component_kernels

DEFAULT_FIT = dict(min_steps=200, max_steps=2000, check_every=50, patience=3,
                   relative_tolerance=1e-5, learning_rate=.03, timeout_seconds=1800.)


def dense_fit(rows, base, model, target, seed=42, settings=None):
    """Each row is [sequence index, channel, value, lower, upper].

    Independent target fits never receive auxiliary rows or shared optimizers.
    Repeated measurements share a latent site but retain separate likelihoods.
    """
    cfg = {**DEFAULT_FIT, **(settings or {})}
    if (cfg['min_steps'] < 1 or cfg['max_steps'] < cfg['min_steps'] or
            cfg['check_every'] < 1 or cfg['patience'] < 1 or
            cfg['relative_tolerance'] < 0 or cfg['learning_rate'] <= 0):
        raise ValueError('invalid convergence settings')
    independent = model == 'independent'
    if independent:
        rows = [[r[0], 0, *r[2:]] for r in rows if r[1] == target]
    kinds = [KINDS[target]] if independent else KINDS
    means = [MEANS[target]] if independent else MEANS
    prior = [[1.]] if independent else PRIOR
    for r in rows:
        ch, value, low, high = r[1:]
        if int(ch) != ch or not 0 <= ch < len(kinds):
            raise ValueError('invalid observation channel')
        if kinds[ch] == 'binary' and value not in (0, 1):
            raise ValueError('binary value must be zero or one')
        if not math.isfinite(value) and not (kinds[ch] == 'quantitative' and math.isnan(value)
                and low < high and (math.isfinite(low) or math.isfinite(high))):
            raise ValueError('invalid observation')
    torch.manual_seed(seed)
    components, powers = component_kernels(base, model)
    data = torch.tensor(rows, dtype=torch.float64) if rows else None
    gp = NumericGP(len(components), base_kernels=components, channel_means=means,
                   num_channels=len(kinds), active_channels=sorted({int(r[1]) for r in rows}),
                   prior_matrix=prior, observed_positions=data[:, :2] if rows else None,
                   variational_mean_init_std=1e-3)
    started = time.perf_counter()
    record = dict(status='prior_only' if not rows else 'max_steps', steps=0, best_step=0,
                  best_negative_elbo=None, trace=[], observed_positions=len(set(tuple(r[:2]) for r in rows)),
                  observations=len(rows), powers=powers, settings=cfg, seed=seed)
    if rows:
        x, y = data[:, :2], data[:, 1:]
        objective = gpytorch.mlls.VariationalELBO(Readouts(channel_kinds=kinds), gp, num_data=len(rows))
        opt = torch.optim.Adam(gp.parameters(), lr=cfg['learning_rate'])
        best, last_check, stable, saved = math.inf, math.inf, 0, None
        gp.train()
        for step in range(1, cfg['max_steps'] + 1):
            if time.perf_counter() - started >= cfg['timeout_seconds']:
                record['status'] = 'timeout'
                break
            opt.zero_grad()
            loss = -objective(gp(x), y)
            val = float(loss.detach())
            if not math.isfinite(val):
                raise ArithmeticError('nonfinite ELBO')
            if val < best:
                best = val
                # Save the parameters which produced this loss, before opt.step.
                saved = {n: p.detach().clone() for n, p in gp.named_parameters()}
                record.update(best_step=step, best_negative_elbo=val)
            loss.backward()
            if any(p.grad is not None and not p.grad.isfinite().all() for p in gp.parameters()):
                raise ArithmeticError('nonfinite ELBO gradient')
            opt.step()
            record['steps'] = step
            if step % cfg['check_every'] == 0:
                improvement = (last_check - best) / max(abs(last_check), 1.) if math.isfinite(last_check) else None
                stable = stable + 1 if improvement is not None and improvement < cfg['relative_tolerance'] else 0
                record['trace'].append(dict(step=step, best_loss=best, relative_improvement=improvement))
                last_check = best
                if step >= cfg['min_steps'] and stable >= cfg['patience']:
                    record['status'] = 'converged'
                    break
        if saved is not None:
            with torch.no_grad():
                for n, p in gp.named_parameters():
                    p.copy_(saved[n])
        gp.variational_strategy._clear_cache()
    gp.eval()
    gp.requires_grad_(False)
    record.update(elapsed_seconds=time.perf_counter() - started, covariance=gp.covariance_diagnostics())
    return gp, record
