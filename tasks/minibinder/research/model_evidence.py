"""Public, pre-fantasy model evidence and data-dependent wet-list authority."""
import math

from ldm_tts.harness import canonical_sha256
from tasks.minibinder.bo.modeling.observations import assay_history_row
from tasks.minibinder.core.schedule import FAST, AFFINITY

VERSION = 'wet-model-evidence-v1'
CHANNELS = {'compute.score': 'C', FAST: 'B', AFFINITY: 'Q'}


def observation_summary(history):
    """Count usable measurements once, using the same affinity conversion as fitting."""
    result = {c: dict(valid=0, failed=0, independent_sequences=0) for c in CHANNELS.values()}
    result['B'].update(positive=0, negative=0)
    result['Q'].update(exact=0, one_sided=0, interval=0)
    unique = {c: set() for c in result}
    used = set()
    for row in history:
        channel = CHANNELS.get(row.get('evaluation'))
        if channel is None:
            continue
        key = row.get('record_id') or canonical_sha256(row)
        if key in used:
            continue
        used.add(key)
        item = result[channel]
        valid = row.get('status') == 'valid'
        try:
            if channel == 'C':
                valid = valid and type(row.get('compute_score')) in (int, float) and math.isfinite(row['compute_score'])
            elif channel == 'B':
                valid = valid and type((row.get('measurement') or {}).get('binding_detected')) is bool
            elif valid:
                kd = row['measurement']['kd']
                valid = kd['relation'] in ('eq', 'lt', 'le', 'gt', 'ge', 'interval')
                parsed = assay_history_row(0, row['sequence'], AFFINITY, row['measurement'])
                valid = valid and (math.isfinite(parsed[2]) or
                    (parsed[3] < parsed[4] and (math.isfinite(parsed[3]) or math.isfinite(parsed[4]))))
        except (KeyError, TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            item['failed'] += 1
            continue
        item['valid'] += 1
        unique[channel].add(row['sequence'])
        if channel == 'B':
            item['positive' if row['measurement']['binding_detected'] else 'negative'] += 1
        elif channel == 'Q':
            relation = row['measurement']['kd']['relation']
            item['exact' if relation == 'eq' else 'interval' if relation == 'interval' else 'one_sided'] += 1
    for c, sequences in unique.items():
        result[c]['independent_sequences'] = len(sequences)
    return result


def override_permission(history, threshold, *, candidates, blocked, quota, candidate_version, model_version):
    count = observation_summary(history)['Q']['valid']
    return dict(enabled=threshold > 0, allowed=threshold > 0 and count < threshold,
                valid_q=count, until_q=threshold, quota=quota,
                candidate_version=candidate_version, model_version=model_version,
                eligible_candidate_ids=[c['candidate_id'] for c in candidates if c['sequence'] not in blocked],
                reason='disabled' if not threshold else 'insufficient_q' if count < threshold else 'q_threshold_reached')


def build_evidence(posterior, representation, candidates, history, *, blocked, candidate_version,
                   model_version, hit_kd_nm, compute_unit='ipSAE'):
    """Use the frozen fitted posterior, never fantasy sites or private evaluation results."""
    import torch
    from tasks.minibinder.bo.modeling.gp import inputs
    from tasks.minibinder.bo.modeling.posterior import FrozenPosterior
    if not isinstance(posterior, FrozenPosterior):
        raise TypeError('model evidence requires a pre-fantasy FrozenPosterior')
    summaries = observation_summary(history)
    observed = {}
    for row in history:
        # The runtime supplies already allowlisted public_history records only.
        observed.setdefault(row['sequence'], {})[row['record_id']] = {
            k: row[k] for k in ('record_id', 'round', 'evaluation', 'status', 'compute_score', 'measurement') if k in row}
    predictions = {c['sequence']: {} for c in candidates}
    threshold = 9. - math.log10(hit_kd_nm)
    normal = torch.distributions.Normal(0., 1.)
    with torch.no_grad():
        # Chunked marginal queries bound memory; they do not condition or refit.
        for offset in range(0, len(candidates), 64):
            batch = candidates[offset:offset+64]
            vectors = torch.stack([representation.hard(c['sequence']) for c in batch])
            for channel, name in enumerate(('C', 'B', 'Q')):
                mean, covariance = posterior.joint(inputs(vectors, channel, vector=True))
                variance = covariance.diagonal().clamp_min(0)
                if not torch.isfinite(mean).all() or not torch.isfinite(variance).all():
                    raise ArithmeticError('nonfinite public model predictions')
                sd = variance.sqrt()
                for i, candidate in enumerate(batch):
                    mu, var, sigma = float(mean[i]), float(variance[i]), float(sd[i])
                    value = dict(mean=mu, variance=var, sd=sigma,
                                 unit=(compute_unit, 'probit_latent', 'pKd')[channel])
                    if name == 'B':
                        value['positive_probability'] = float(normal.cdf(mean[i] / (1+variance[i]).sqrt()))
                    elif name == 'Q':
                        value['hit_probability'] = (float(normal.cdf((mean[i]-threshold)/sd[i]))
                            if sigma > 0 else float(mu >= threshold))
                        # pKd-to-Kd is monotone: this is a median, not an arithmetic mean.
                        value['kd_median_nm'] = 10. ** (9.-mu) if -300 < 9.-mu < 300 else None
                    predictions[candidate['sequence']][name] = value
    covariance = posterior.model.covariance_diagnostics()
    for component in covariance['components']:
        active = component['active_channels']
        component['prior_fixed_scale_channels'] = [i for i in range(3) if i not in active]
        component['prior_fixed_correlation_pairs'] = [[i, j] for i in range(3) for j in range(i+1, 3)
                                                     if i not in active or j not in active]
    return dict(version=VERSION, candidate_version=candidate_version, model_version=model_version,
                history_digest=canonical_sha256(history), data_summary=summaries,
                channel_order=['C', 'B', 'Q'], covariance=covariance, hit_kd_nm=hit_kd_nm,
                prior_channel_means=posterior.model.channel_means.detach().tolist(),
                posterior='fitted_latent_without_fantasy',
                caution='Data counts and small model variance do not establish predictive reliability. '
                        'Sampling intervals exclude model error and candidate-search error.',
                candidates=[dict(candidate_id=c['candidate_id'], sequence=c['sequence'],
                                 eligible=c['sequence'] not in blocked,
                                 predictions=predictions[c['sequence']],
                                 observations=list(observed.get(c['sequence'], {}).values())) for c in candidates])
