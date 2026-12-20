"""Public Boltz prediction tool. No access to the oracle artifact namespace."""
import json
from functools import lru_cache
from pathlib import Path

from experiment_service.service import digest
from .structure_provider import hash_file, prediction_device, stage
from .structure_artifacts import file_ref, validate_sequences

PROVIDER = 'local.boltz_structure'
EVALUATION = 'compute.structure.boltz2'


@lru_cache(maxsize=16)
def _asset_hash(path, size, modified):
    return hash_file(Path(path))


def load_profile(path, target):
    p = json.loads(Path(path).read_text())
    required = {'target', 'target_sequence', 'boltz', 'cache', 'model_version', 'gpu_pool', 'seed', 'timeout_s'}
    if not isinstance(p, dict) or set(p) != required or p['target'] != target:
        raise ValueError('public Boltz profile requires ' + ', '.join(sorted(required)))
    if not isinstance(p['target_sequence'], str) or not p['target_sequence'] or set(p['target_sequence']) - set('ACDEFGHIKLMNPQRSTVWY'):
        raise ValueError('invalid public Boltz target sequence')
    if not isinstance(p['gpu_pool'], list) or not p['gpu_pool'] or any(type(g) is not int or g < 0 for g in p['gpu_pool']):
        raise ValueError('public Boltz gpu_pool requires nonnegative device indices')
    if (type(p['seed']) is not int or not 0 <= p['seed'] < 2**32
            or type(p['timeout_s']) not in (int, float) or not 0 < p['timeout_s'] < float('inf')):
        raise ValueError('invalid public Boltz seed/timeout')
    if not isinstance(p['model_version'], str) or not p['model_version']:
        raise ValueError('public Boltz model_version is required')
    assets = {}
    from tasks.antibody.tools.complex_screening import boltz
    for name, path in {'boltz': Path(p['boltz']), 'weights': Path(p['cache']) / 'boltz2_conf.ckpt',
                       'wrapper': Path(boltz.__file__)}.items():
        if not path.is_absolute() or not path.is_file():
            raise ValueError(f'public Boltz {name} must be an installed absolute file')
        stat = path.stat()
        assets[name] = _asset_hash(str(path), stat.st_size, stat.st_mtime_ns)
    return p, assets


def validate_route(row):
    if (row['evaluation'] != EVALUATION or row['target'] == '*' or row['result_unit'] != 'structure'
            or row['delivery'] != 'automatic' or row['feedback_source'] != 'external'):
        raise ValueError('public Boltz requires a named automatic external structure route')
    cfg = row['config']
    if not isinstance(cfg, dict) or 'profile' not in cfg or cfg.keys() - {'profile', 'fingerprint'}:
        raise ValueError('public Boltz requires an installed profile')
    if not Path(cfg['profile']).is_absolute():
        raise ValueError('public Boltz profile must be absolute')
    p, assets = load_profile(cfg['profile'], row['target'])
    row['config'] = dict(profile=cfg['profile'], fingerprint=digest([p, assets]))


def evaluate(base, spec, route):
    from tasks.antibody.tools.complex_screening.boltz import predict
    from .feedback.contracts import canonical_sequence
    p, assets = load_profile(route['config']['profile'], spec['target_construct_id'])
    if route['config']['fingerprint'] != digest([p, assets]):
        raise ValueError('public Boltz profile changed; apply a new route')
    seq = canonical_sequence(spec['sequence'])
    identity = digest(['public-boltz-v1', seq, {k: v for k,v in p.items() if k not in {'gpu_pool', 'timeout_s'}}, assets])[7:]
    def run(attempt):
        source = attempt / 'input.yaml'
        source.write_text(json.dumps({'version': 1, 'sequences': [
            {'protein': {'id': c, 'sequence': s, 'msa': 'empty'}} for c,s in [('A',p['target_sequence']),('B',seq)]]}))
        with prediction_device(base, p['gpu_pool']) as gpu:
            output = attempt / 'prediction'
            record = predict(source, output, p['boltz'], p['cache'], gpu, p['seed'], 1, p['timeout_s'])
        pose = record['predictions'][0]
        validate_sequences(output / pose['structure'], p['target_sequence'], seq)
        return dict(model='boltz2', model_version=p['model_version'], target_chain='A', binder_chain='B',
                    **{k: file_ref(base, output / pose[k]) for k in ('structure', 'pae', 'plddt')})
    folded, reused = stage(base, identity, 'boltz2-public', run)
    descriptor = folded['value']
    return dict(status='completed', structure_id=identity, structure_artifact=descriptor,
                artifact_ref=descriptor['structure']['ref'], physical_executions=[folded['execution']],
                reused_stages=['boltz2-public'] if reused else [])
