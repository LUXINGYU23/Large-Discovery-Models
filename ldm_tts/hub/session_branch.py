"""Session-local assay routing and node fork management."""
from pathlib import Path
import sys

from ldm_tts.session import Checkpoints


def assay_route(session, evaluation, target):
    if session['config'].get('assay_backend') != 'wet' or evaluation not in {
            'supernatant_binding', 'purified_affinity'}:
        return None
    return dict(evaluation=evaluation, target=target, provider='manual.cro', config={},
                delivery='manual', destination='CRO', feedback_source='external',
                result_unit='boolean' if evaluation == 'supernatant_binding' else 'M',
                route_version='session-wet-v1', provider_version='1', is_mock=False)


def checkpoints(hub, sid):
    rows = Checkpoints(hub.session(sid)['run_dir']).list()
    return {'items': [{k: r[k] for k in ('id', 'round', 'phase', 'created_at', 'adapter')} for r in rows]}


def fork(hub, sid, body):
    source = hub.session(sid)
    root = hub.data_dir / 'sessions' / body['new_session']
    from ldm_tts.session import _id
    _id(body['new_session'])
    store = Checkpoints(source['run_dir'])
    lineage = store.fork(body['checkpoint'], body['new_session'], root, body.get('assay_backend', 'wet'))
    config = dict(managed=True, preset='session-fork', launch_state='paused', lineage=lineage,
                  assay_backend=lineage['assay_backend'],
                  command=[sys.executable, '-m', 'ldm_tts.session', 'run', '--session', str(root)],
                  **{k:v for k,v in source['config'].items() if k in {
                      'requirements', 'protein_design_backends', 'protein_design_budget', 'compute_ceiling'}})
    return hub.register_session(dict(id=body['new_session'], method=source['method'],
                                     run_dir=str(root), config=config))
