"""Session-scoped artifact access and design execution quotas."""
import json
import re

from experiment_service.service import Problem
from .catalog import BACKENDS, BINDERS, EVALUATIONS, PROVIDER, operation


def artifact(hub, sid, identity):
    if not sid or not re.fullmatch('[0-9a-f]{64}', identity):
        raise Problem(422, 'A session and valid artifact ID are required')
    row = hub.store.row("SELECT e.result FROM experiments e JOIN hub_bindings b USING(experiment_id) "
        "WHERE b.session_id=? AND e.state='SUCCEEDED' AND json_extract(e.result,'$.artifact_id')=? LIMIT 1",
        (sid, identity))
    if row is None:
        lineage = hub.session(sid)['config'].get('lineage', {})
        if identity not in lineage.get('inherited_design_artifacts', []):
            raise Problem(422, 'Design artifact is not available to this session')
        return artifact(hub, lineage['parent_session'], identity)
    result = json.loads(row['result'])
    return {'artifact_id': identity, **result['design']}


def admit(hub, session, spec):
    budget = session['config'].get('protein_design_budget', 0)
    if type(budget) is not int or budget < 1:
        raise Problem(429, 'No protein_design_budget allocated to this session')
    backend = spec['design']['backend']
    if backend not in session['config'].get('protein_design_backends', []):
        raise Problem(422, f'Backend {backend} is not enabled for this session')
    target = session['config'].get('requirements', {}).get('target') or session['config'].get('target')
    if spec['target_construct_id'] != target:
        raise Problem(422, 'Design task must match the session target')
    if backend not in BINDERS:
        parent = artifact(hub, session['id'], spec['design']['artifact_id'])
        if parent['target_construct_id'] != target:
            raise Problem(422, 'Backbone belongs to a different target')
        if parent.get('backbone_atoms') == 'CA' and backend != 'proteinmpnn':
            raise Problem(422, 'This artifact contains C-alpha coordinates only; use ProteinMPNN with its CA checkpoint')
        positions = spec['design'].get('fixed_positions', [])
        if any(i > parent['length'] for i in positions):
            raise Problem(422, '/fixed_positions: position exceeds backbone length')
        if positions and not parent.get('sequence'):
            raise Problem(422, 'Cannot fix sequence positions on a backbone without a designed sequence')
    used = hub.store.row("SELECT count(*) AS n FROM hub_bindings b JOIN experiments e USING(experiment_id) "
                        "WHERE b.session_id=? AND json_extract(e.spec,'$.evaluation') LIKE 'design.%'",
                        (session['id'],))['n']
    if used >= budget:
        raise Problem(429, f'Protein design output-attempt budget exhausted ({used}/{budget})')


def capabilities(hub, sid=None):
    session = hub.session(sid) if sid else None
    config = session['config'] if session else {}
    target = config.get('requirements', {}).get('target') or config.get('target')
    rows = []
    for backend in BACKENDS:
        route = next((r for r in hub.routes()['routes'] if r['evaluation'] == operation(backend)
                      and r['provider'] == PROVIDER and (not target or r['target'] == target)), None)
        rows.append(dict(backend=backend, capability='binder' if backend in BINDERS else 'sequence',
            installed=route is not None, enabled=bool(route and backend in config.get('protein_design_backends', [])),
            evaluation=operation(backend)))
    used = hub.store.row("SELECT count(*) AS n FROM hub_bindings b JOIN experiments e USING(experiment_id) "
                         "WHERE b.session_id=? AND json_extract(e.spec,'$.evaluation') LIKE 'design.%'",
                         (sid,))['n'] if sid else 0
    budget = config.get('protein_design_budget', 0)
    return dict(items=rows, budget=budget, used=used, remaining=max(0,budget-used),
                budget_unit='requested output attempts, including failed attempts')
