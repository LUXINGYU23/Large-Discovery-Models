"""One capability catalog; model backends are installed by the operator."""

BINDERS = ('rfd3', 'pxdesign', 'boltzgen', 'rfdiffusion', 'genie3', 'freebindcraft', 'proteina_complexa')
SEQUENCERS = ('proteinmpnn', 'solublempnn', 'solublecaliby')
BACKENDS = BINDERS + SEQUENCERS
PROVIDER = 'local.protein_design'
TOOLS = ('list_design_tools', 'design_binder', 'design_sequence', 'tool_status', 'get_artifact')


def operation(backend):
    if backend not in BACKENDS:
        raise ValueError(f'Unknown backend {backend!r}; expected one of {BACKENDS}')
    return ('design.binder.' if backend in BINDERS else 'design.sequence.') + backend


EVALUATIONS = frozenset(map(operation, BACKENDS))


def declarations():
    return tuple({'name': name, 'input': 'design_request', 'category': 'protein_design'}
                 for name in ('design_binder', 'design_sequence'))


def schemas():
    integer = {'type': 'integer', 'minimum': 1}
    common = {'request_id': {'type': 'string', 'minLength': 1, 'maxLength': 120},
              'count': {'type': 'integer', 'minimum': 1, 'maximum': 1000},
              'seed': {'type': 'integer', 'minimum': 0, 'maximum': 2**32-1},
              'round': integer}
    return {
        'list_design_tools': {'type': 'object', 'properties': {}, 'additionalProperties': False},
        'design_binder': {'type': 'object', 'additionalProperties': False,
            'properties': {**common, 'backend': {'type': 'string', 'enum': list(BINDERS)},
                           'length': {'type': 'integer', 'minimum': 40, 'maximum': 100}},
            'required': ['request_id', 'backend', 'length', 'count', 'seed', 'round']},
        'design_sequence': {'type': 'object', 'additionalProperties': False,
            'properties': {**common, 'backend': {'type': 'string', 'enum': list(SEQUENCERS)},
                'artifact_id': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                'temperature': {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 2},
                'fixed_positions': {'type': 'array', 'uniqueItems': True,
                                    'items': {'type': 'integer', 'minimum': 1, 'maximum': 100}}},
            'required': ['request_id', 'backend', 'artifact_id', 'count', 'seed', 'round']},
        'tool_status': {'type': 'object', 'additionalProperties': False,
            'properties': {'request_id': {'type': 'string'}}, 'required': ['request_id']},
        'get_artifact': {'type': 'object', 'additionalProperties': False,
            'properties': {'artifact_id': {'type': 'string'}}, 'required': ['artifact_id']},
    }
