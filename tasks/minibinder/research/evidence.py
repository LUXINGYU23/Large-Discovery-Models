"""Allowlisted experimental evidence. Backend provenance stays in host storage."""
from ldm_tts.harness import canonical_sha256


def measurement(value):
    if value is None:
        return None
    if type(value.get('binding_detected')) is bool:
        return {'binding_detected': value['binding_detected']}
    kd = value.get('kd', {})
    result = {k: kd[k] for k in ('relation', 'unit', 'value', 'lower', 'upper') if k in kd}
    if not result:
        return None
    return {'kd': result}


def public_history(state):
    """No backend names, raw receipts, paths, diagnostics, probability or oracle IDs."""
    records = []
    rounds = state['completed_rounds'] + ([state['current']] if state.get('current') else [])
    for row in rounds:
        for item in row.get('calls', ()):
            score = item['score']
            records.append(dict(record_id=canonical_sha256(['C', item['sequence'], row['round']]),
                sequence=item['sequence'], round=row['round'], evaluation='compute.score',
                status='valid' if score is not None else 'unavailable',
                compute_score=float(score) if score is not None else None))
        for item in row.get('wet', ()):
            value = measurement(item['measurement'])
            records.append(dict(record_id=canonical_sha256([row['assay'], item['sequence'], row['round']]),
                sequence=item['sequence'], round=row['round'], evaluation=row['assay'],
                status=item.get('outcome', 'valid' if value is not None else 'unavailable'), measurement=value))
    return records


def research_contract(settings, horizon='remaining_rounds'):
    from tasks.minibinder.bo.settings import hit_objective
    result = settings.public()
    result['purified_objective'] = hit_objective(settings.hit_kd_nm)
    if horizon == 'one_step':
        result.pop('gain_threshold_hits', None)
        result.update(acquisition_horizon=horizon, compute_controller='agent',
                      compute_decision='Decide independently from public evidence; no host gain gate.')
    return result


def recommendation(record, *, compute, settings, horizon='remaining_rounds'):
    """Only the host's raw decision log uses the optimizer's generic gain field."""
    if horizon == 'one_step':
        # No acquisition gains, sampling errors, comparisons or thresholds in
        # the Agent context. A valid fallback list remains executable.
        status = record.get('unavailable_reason') or ('time_protection' if record.get('time_protection') else 'available')
        output = dict(kind='compute_advice' if compute else 'wet_recommendation',
                    acquisition_horizon=horizon, status=status,
                    selected_sequences=record.get('selected_sequences', []),
                    selected_policy=record.get('selected_policy'),
                    prediction_summary=record.get('prediction_summary', []),
                    hit_kd_nm=settings.hit_kd_nm,
                    executable=bool(record.get('selected_sequences')) and not record.get('unavailable_reason'),
                    decision_authority='agent' if compute else
                        'gp_with_conditional_agent_override' if settings.wet_override_until_q else 'gp',
                    time_protection=bool(record.get('time_protection')))
        if 'model_evidence' in record:
            output['model_evidence'] = record['model_evidence']
        return output
    fields = ('selected_sequences', 'selected_policy', 'confirmed', 'decision',
              'paired_se_hits', 'interval95_hits', 'time_protection', 'screen_paths')
    output = {k: record[k] for k in fields if k in record}
    gain = record.get('mean_gain_hits') if record.get('confirmed') else None
    status = record.get('unavailable_reason')
    if not status and gain is None:
        status = ('no_comparison' if record['decision'] == 'terminal_probability' else
                  'timeout' if record.get('time_protection') else 'unconfirmed')
    output.update(utility='additional hits across scheduled purified rounds', hit_kd_nm=settings.hit_kd_nm,
                  status=status or 'available', experimental_slot_count=settings.purified_slots)
    if compute:
        output.update(kind='compute_advice', comparison='compute_batch_vs_no_compute',
                      compute_gain_hits=gain, suggested_threshold_hits=settings.gain_threshold_hits,
                      suggested_execute=None if gain is None else gain > settings.gain_threshold_hits,
                      executable=bool(record.get('selected_sequences')) and status is None)
    else:
        output.update(kind='wet_recommendation', comparison='challenger_vs_baseline' if
                      status != 'no_comparison' else None, challenger_gain_hits=gain,
                      selected_gain_hits=record.get('selected_gain_hits'))
    if 'model_evidence' in record:
        output['model_evidence'] = record['model_evidence']
    return output
