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


def recommendation(record, threshold=.1, settings=None):
    from tasks.minibinder.bo.settings import ExperimentSettings
    settings = settings or ExperimentSettings()
    fields = ('selected_sequences', 'selected_policy', 'confirmed', 'decision', 'mean_gain_hits',
              'paired_se_hits', 'interval95_hits', 'time_protection', 'screen_paths', 'selected_gain_hits')
    output = {k: record[k] for k in fields if k in record}
    output.update(utility='additional hits across scheduled purified rounds', hit_kd_nm=settings.hit_kd_nm,
                  suggested_threshold_hits=threshold, experimental_slot_count=settings.purified_slots)
    return output
