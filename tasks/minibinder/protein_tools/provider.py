"""Installed model execution. Agent arguments never contain commands or host paths."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from functools import lru_cache
from contextlib import nullcontext

from experiment_service.service import digest
from ldm_tts.engine.run_store import atomic_json_write
from tasks.minibinder.structure_provider import hash_file, stage, prediction_device
from .catalog import BACKENDS, operation


class DesignExecutionError(RuntimeError):
    """Safe public failure; detailed native logs remain with the operator."""


@lru_cache(maxsize=128)
def _fingerprint(path, size, mtime_ns):
    return hash_file(Path(path))


def fingerprint(path):
    path = Path(path); stat = path.stat()
    return _fingerprint(str(path), stat.st_size, stat.st_mtime_ns)


def profile(path):
    p = json.loads(Path(path).read_text(encoding='utf-8'))
    allowed = {'backend', 'target', 'target_pdb', 'target_chain', 'python', 'source_root',
               'gpu_pool', 'device', 'timeout_s', 'cpu_threads', 'parameters', 'assets', 'version'}
    if not isinstance(p, dict) or set(p)-allowed or p.get('backend') not in BACKENDS:
        raise ValueError('Invalid protein design profile or unknown backend')
    for key in ('target', 'target_chain', 'version'):
        if not isinstance(p.get(key), str) or not p[key]:
            raise ValueError(f'Profile requires {key}')
    for key in ('python', 'target_pdb', 'source_root'):
        file = Path(p.get(key, ''))
        if not file.is_absolute() or not file.exists():
            raise ValueError(f'Profile {key} must identify an installed absolute path')
    if not isinstance(p.get('assets'), dict) or not p['assets']:
        raise ValueError('Profile must declare model/source assets')
    required = {'checkpoint'} | {
        'boltzgen': {'inverse_checkpoint', 'molecules'},
        'genie3': {'model_config'},
        'proteina_complexa': {'autoencoder'},
        'freebindcraft': {'advanced_config', 'filters'},
    }.get(p['backend'], set())
    if p['backend'] == 'freebindcraft':
        required.discard('checkpoint')
    if required - p['assets'].keys():
        raise ValueError(f'Missing required assets: {sorted(required-p["assets"].keys())}')
    assets = {}
    for key, value in p['assets'].items():
        file = Path(value)
        if not file.is_absolute() or not file.is_file():
            raise ValueError(f'Missing asset {key}: {value}')
        assets[key] = fingerprint(file)
    assets['target'] = fingerprint(p['target_pdb'])
    p.setdefault('device', 'cuda')
    if p['device'] not in ('cuda', 'cpu') or (p['device'] == 'cpu' and p['backend'] != 'rfdiffusion'):
        raise ValueError('Only RFdiffusion currently supports an explicit CPU profile')
    gpus = p.get('gpu_pool')
    if not isinstance(gpus, list) or (not gpus and p['device'] == 'cuda') or any(type(x) is not int or x < 0 for x in gpus):
        raise ValueError('gpu_pool requires nonnegative device IDs')
    for key, default in [('timeout_s', 3600), ('cpu_threads', 2)]:
        p.setdefault(key, default)
        if type(p[key]) is not int or p[key] < 1:
            raise ValueError(f'{key} must be positive')
    p.setdefault('parameters', {})
    if not isinstance(p['parameters'], dict):
        raise ValueError('Profile parameters must be an object')
    for key in {'pxdesign': ('ccd_dir',), 'freebindcraft': ('af_params_dir',)}.get(p['backend'], ()):
        directory = Path(p['parameters'].get(key, ''))
        if not directory.is_absolute() or not directory.is_dir():
            raise ValueError(f'Profile parameters.{key} must identify an installed directory')
    return p, assets


def validate_route(row):
    cfg = row['config']
    if set(cfg)-{'profile', 'fingerprint'} or not isinstance(cfg.get('profile'), str):
        raise ValueError('Design provider requires a profile path')
    p, assets = profile(cfg['profile'])
    if row['evaluation'] != operation(p['backend']) or row['target'] != p['target']:
        raise ValueError('Design route must match its profile backend and target')
    if row['feedback_source'] != 'external' or row['delivery'] != 'automatic':
        raise ValueError('Protein design provider executes real local models automatically')
    cfg['fingerprint'] = digest([p, assets])


def evaluate(base, spec, route):
    p, assets = profile(route['config']['profile'])
    if digest([p, assets]) != route['config']['fingerprint']:
        raise ValueError('Design profile changed; reapply the route before executing')
    physical = {k:v for k,v in spec['design'].items() if k != 'round'}
    identity = digest([physical, spec['target_construct_id'], route['config']['fingerprint']])[7:]
    parent = None
    if 'artifact_id' in spec['design']:
        parent = json.loads((base/'design'/spec['design']['artifact_id']/'completed.json').read_text())['value']

    def execute(attempt):
        with (prediction_device(base, p['gpu_pool']) if p['device'] == 'cuda' else nullcontext(-1)) as gpu:
            job = dict(profile=p, input=spec['design'], target=spec['target_construct_id'],
                       parent=parent, output=str(attempt), gpu=gpu)
            atomic_json_write(attempt/'input.json', job)
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'OMP_NUM_THREADS': str(p['cpu_threads']),
                   'MKL_NUM_THREADS': str(p['cpu_threads']), 'OPENBLAS_NUM_THREADS': str(p['cpu_threads']),
                   'WANDB_MODE': 'disabled'}
            root = str(Path(__file__).resolve().parents[3])
            # Backend interpreters may use a different Python ABI than Hub/BO.
            # Their own environment owns torch and native extensions.
            env['PYTHONPATH'] = root
            with (attempt/'model.log').open('wb') as log:
                child = subprocess.Popen([p['python'], '-m', 'tasks.minibinder.protein_tools.worker', str(attempt/'input.json')],
                    stdout=log, stderr=log, env=env, start_new_session=True)
                try:
                    code = child.wait(timeout=p['timeout_s'])
                except subprocess.TimeoutExpired:
                    if os.name == 'posix':
                        os.killpg(child.pid, signal.SIGKILL)
                    else:
                        child.kill()
                    child.wait()
                    raise
            if code:
                raise DesignExecutionError(f'{p["backend"]} exited with code {code}; no accepted artifact was produced. '
                    f'Design identity {identity}; ask the operator to inspect its model.log. '
                    'Do not claim this attempt generated a valid sequence.')
        result = json.loads((attempt/'result.json').read_text())
        result.update(backend=p['backend'], model_version=p['version'], seed=spec['design']['seed'],
                      target_construct_id=p['target'], parent_artifact_id=spec['design'].get('artifact_id'),
                      protocol=route['config']['fingerprint'])
        return result

    record, reused = stage(base, identity, 'design', execute)
    public = {k:v for k,v in record['value'].items() if k not in {'structure_path'}}
    return dict(status='completed', artifact_id=identity, design=public,
                artifact_ref=str(Path(record['value']['structure_path']).relative_to(base)),
                physical_executions=[record['execution']], reused_stages=['design'] if reused else [])
