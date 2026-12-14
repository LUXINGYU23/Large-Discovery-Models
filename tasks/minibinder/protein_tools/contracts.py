"""Validate design requests before routing, without requiring an input sequence."""
import math
import re

from experiment_service.service import digest
from .catalog import BINDERS, SEQUENCERS, operation


def arguments(name, data):
    if not isinstance(data, dict):
        raise ValueError('/arguments: expected an object')
    allowed = {'backend', 'count', 'seed', 'round', 'length'} if name == 'design_binder' else {
        'backend', 'count', 'seed', 'round', 'artifact_id', 'temperature', 'fixed_positions'}
    required = {'backend', 'count', 'seed', 'round', 'length' if name == 'design_binder' else 'artifact_id'}
    errors = []
    for key in sorted(required-data.keys()):
        errors.append(f'/{key}: required field is missing')
    for key in sorted(data.keys()-allowed):
        errors.append(f'/{key}: unsupported field')
    backends = BINDERS if name == 'design_binder' else SEQUENCERS
    if data.get('backend') not in backends:
        errors.append(f'/backend: expected one of {backends}, got {data.get("backend")!r}')
    for key, low, high in [('count', 1, 1000), ('seed', 0, 2**32-1), ('round', 1, 100000)]:
        value = data.get(key)
        if type(value) is not int or not low <= value <= high:
            errors.append(f'/{key}: expected integer in [{low}, {high}], got {value!r}')
    if name == 'design_binder':
        value = data.get('length')
        if type(value) is not int or not 40 <= value <= 100:
            errors.append(f'/length: expected 40–100 aa, got {value!r}')
    else:
        if not re.fullmatch(r'[0-9a-f]{64}', str(data.get('artifact_id', ''))):
            errors.append('/artifact_id: expected a registered design artifact SHA256 ID')
        t = data.get('temperature', .1)
        if type(t) not in (float, int) or not math.isfinite(t) or not 0 < t <= 2:
            errors.append(f'/temperature: expected finite value in (0, 2], got {t!r}')
        positions = data.get('fixed_positions', [])
        if not isinstance(positions, list) or any(type(i) is not int or not 1 <= i <= 100 for i in positions):
            errors.append('/fixed_positions: expected one-based binder residue indices in [1,100]')
        elif len(set(positions)) != len(positions):
            errors.append('/fixed_positions: duplicate residue index')
    if errors:
        raise ValueError('\n'.join(errors))
    return dict(data)


def validate_spec(spec):
    expected = {'evaluation', 'target_construct_id', 'round', 'design'}
    if set(spec) != expected or not isinstance(spec['target_construct_id'], str) or not spec['target_construct_id']:
        raise ValueError('Design spec requires evaluation, target_construct_id, round and design')
    name = 'design_binder' if spec['evaluation'].startswith('design.binder.') else 'design_sequence'
    data = arguments(name, spec['design'])
    if operation(data['backend']) != spec['evaluation'] or data['round'] != spec['round'] or data['count'] != 1:
        raise ValueError('Design job must match its evaluation/round and contain one output attempt')


def evaluations(session, name, data):
    data = arguments(name, data)
    target = session['config'].get('requirements', {}).get('target') or session['config'].get('target')
    if not target:
        raise ValueError('Session must declare its target construct')
    for index in range(data['count']):
        item = dict(data, count=1, seed=(data['seed']+index) % 2**32)
        spec = dict(evaluation=operation(data['backend']), target_construct_id=target,
                    round=data['round'], design=item)
        eid = session['id']+'.compute.design-'+digest(spec)[7:31]
        yield eid, dict(campaign_id=session['id']+'.compute', kind='minibinder.compute', kind_version='1', spec=spec), False
