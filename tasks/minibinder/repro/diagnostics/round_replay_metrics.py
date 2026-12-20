"""Public-receipt predictive metrics, with explicit censoring denominators."""
import math
import numpy as np
from scipy.special import ndtr, log_ndtr
from scipy.stats import rankdata, spearmanr


def binary_metrics(y, probability):
    y = np.asarray(y); p = np.asarray(probability).clip(1e-12, 1-1e-12)
    out = dict(n=len(y), brier=float(np.mean((p-y)**2)),
               log_loss=float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))))
    n1, n0 = int(y.sum()), int(len(y)-y.sum())
    out['auroc'] = float((rankdata(p)[y==1].sum()-n1*(n1+1)/2)/(n1*n0)) if n1 and n0 else None
    bins = []
    for i in range(10):
        mask = np.minimum((p*10).astype(int), 9) == i
        if mask.any():
            bins.append(dict(left=i/10, n=int(mask.sum()), predicted=float(p[mask].mean()), observed=float(y[mask].mean())))
    out['calibration'] = bins
    out['ece'] = float(sum(b['n']*abs(b['predicted']-b['observed']) for b in bins)/len(y))
    return out


def hit_label(row, threshold):
    if row['value'] is not None:
        return int(row['value'] >= threshold)
    if row['lower'] is not None and row['lower'] >= threshold:
        return 1
    if row['upper'] is not None and row['upper'] < threshold:
        return 0
    # pKd upper==threshold is also a definite non-hit for strictly greater Kd.
    kd = (row.get('measurement') or {}).get('kd', {})
    if row['upper'] == threshold and kd.get('relation') == 'gt':
        return 0
    return None


def enrichment(rows, p, threshold):
    labels = [hit_label(r, threshold) for r in rows]
    all_known = [y for y in labels if y is not None]
    base = float(np.mean(all_known)) if all_known else None
    out = {}
    # Rank the full batch first. Do NOT remove unknown censored outcomes before ranking.
    order = np.argsort(-np.asarray(p), kind='stable')
    for k in (8, 16):
        chosen = [labels[i] for i in order[:k]]
        known = [y for y in chosen if y is not None]
        rate = float(np.mean(known)) if known else None
        out[str(k)] = dict(selected=len(chosen), decidable=len(known), hits=sum(known), hit_rate=rate,
                           enrichment=rate/base if rate is not None and base else None)
    return out


def evaluate(rows, mean, variance, thresholds=(10.,100.)):
    if not rows:
        return dict(n=0)
    mu, var = np.asarray(mean), np.asarray(variance)
    if not np.isfinite(mu).all() or not np.isfinite(var).all() or (var <= 0).any():
        raise ArithmeticError('invalid predictive moments')
    if rows[0]['channel'] == 1:
        y = [r['value'] for r in rows]; p = ndtr(mu/np.sqrt(1+var))
        out = binary_metrics(y, p)
        out['top'] = enrichment([dict(r, value=r['value'], lower=None, upper=None) for r in rows], p, .5)
        return out
    sd = np.sqrt(var+.25**2); logs = []; exact = []
    for i,r in enumerate(rows):
        if r['value'] is not None:
            logs.append(-.5*((r['value']-mu[i])/sd[i])**2 - np.log(sd[i]) - .5*np.log(2*np.pi)); exact.append(i)
        elif r['lower'] is None:
            logs.append(log_ndtr((r['upper']-mu[i])/sd[i]))
        elif r['upper'] is None:
            logs.append(log_ndtr((mu[i]-r['lower'])/sd[i]))
        else:
            a,b = (r['lower']-mu[i])/sd[i], (r['upper']-mu[i])/sd[i]
            l,h = (log_ndtr(-a),log_ndtr(-b)) if a>0 else (log_ndtr(b),log_ndtr(a))
            logs.append(l+np.log(-np.expm1(h-l)))
    out = dict(n=len(rows), nll=float(-np.mean(logs)), exact_n=len(exact), hits={})
    if exact:
        y = np.array([rows[i]['value'] for i in exact]); err = mu[exact]-y
        rho = float(spearmanr(mu[exact],y).statistic) if len(y)>2 and np.ptp(y)>0 and np.ptp(mu[exact])>0 else None
        out.update(mae=float(np.abs(err).mean()), rmse=float(np.sqrt(np.mean(err**2))), spearman=rho,
                   exact_90_coverage=float(np.mean(np.abs(err)<=1.644854*sd[exact])))
    for nm in thresholds:
        threshold = 9-math.log10(nm)
        labels = [hit_label(r,threshold) for r in rows]; ids = [i for i,y in enumerate(labels) if y is not None]
        # Compare noisy public assay labels to the predictive assay probability.
        # Latent hit probabilities are retained separately in worker predictions.
        p = ndtr((mu-threshold)/sd)
        out['hits'][str(nm)] = dict(decidable=len(ids), ambiguous=len(rows)-len(ids),
            brier=float(np.mean((p[ids]-np.array([labels[i] for i in ids]))**2)) if ids else None,
            top=enrichment(rows,p,threshold))
    return out
