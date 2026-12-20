"""Immutable runtime checkpoints and explicit, paused session forks.

Task adapters choose coherent boundaries and enumerate public state. This store
never snapshots an entire run, a provider database, or a live process.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import random
import sys
import time
from uuid import uuid4

from ldm_tts.engine.run_store import atomic_json_write

VERSION = 1
IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,190}$")


def _id(value):
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value) or value in {'.', '..'}:
        raise ValueError('invalid session/checkpoint identifier')
    return value


def encode(value):
    if isinstance(value, Path):
        return {'__path__': str(value.resolve())}
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f'unsupported runtime configuration type: {type(value).__name__}')


def decode(value):
    if isinstance(value, dict):
        if set(value) == {'__path__'}:
            return Path(value['__path__'])
        return {k: decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode(v) for v in value]
    return value


class Checkpoints:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.directory = self.root / 'checkpoints'

    def initialize(self, args, adapter):
        config = dict(version=VERSION, task='minibinder', adapter=adapter,
                      session_id=args.campaign_id, args=encode(vars(args)))
        repo = Path(__file__).resolve().parents[1]
        config['code'] = {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (Path(__file__), repo/'tasks/minibinder/session_adapter.py',
                                    repo/'tasks/minibinder/core/real_agent.py',
                                    repo/'tasks/minibinder/bo/runtime/research.py')}
        path = self.root / 'session-runtime.json'
        if not path.exists():
            atomic_json_write(path, config)
        else:
            saved = json.loads(path.read_text())
            if saved['session_id'] != args.campaign_id or saved['adapter'] != adapter:
                raise ValueError('session runtime identity changed')
        return self

    def list(self):
        return [json.loads(p.read_text()) for p in sorted(self.directory.glob('nodes/*.json'))]

    def get(self, node):
        path = self.directory / 'nodes' / (_id(node) + '.json')
        if not path.is_file():
            raise ValueError('complete checkpoint unavailable; historical state cannot be reconstructed')
        data = json.loads(path.read_text())
        if data['version'] != VERSION:
            raise ValueError('unsupported checkpoint version')
        return data

    def save(self, node, *, phase, round_number, files, state):
        destination = self.directory / 'nodes' / (_id(node) + '.json')
        if destination.exists():
            return self.get(node)
        runtime = json.loads((self.root / 'session-runtime.json').read_text())
        objects = self.directory / 'objects'
        objects.mkdir(parents=True, exist_ok=True)
        manifest = {}
        for item in sorted(set(Path(p) for p in files)):
            if item.is_symlink():
                raise ValueError(f'checkpoint refuses symlink: {item.name}')
            if not item.is_file():
                continue
            rel = item.resolve().relative_to(self.root).as_posix()
            if rel.startswith('checkpoints/') or '..' in Path(rel).parts:
                raise ValueError('invalid checkpoint member')
            raw = item.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            obj = objects / digest
            if not obj.exists():
                tmp = objects / (digest + '.' + uuid4().hex)
                tmp.write_bytes(raw)
                os.replace(tmp, obj)
            manifest[rel] = digest
        record = dict(version=VERSION, id=node, session_id=runtime['session_id'],
                      adapter=runtime['adapter'], phase=phase, round=round_number,
                      created_at=time.time(), runtime=runtime, files=manifest, state=state)
        record['rng'] = {'python': random.getstate()}
        if 'numpy' in sys.modules:
            np = sys.modules['numpy']
            name, keys, pos, gaussian, cached = np.random.get_state()
            record['rng']['numpy'] = [name, keys.tolist(), pos, gaussian, cached]
        if 'torch' in sys.modules:
            record['rng']['torch_cpu'] = sys.modules['torch'].get_rng_state().tolist()
        atomic_json_write(destination, record)
        return record

    def fork(self, node, new_session, destination, backend='wet'):
        _id(new_session)
        record = self.get(node)
        destination = Path(destination).resolve()
        if destination.exists():
            raise ValueError('destination already exists; forks never overwrite sessions')
        if backend not in {'wet', 'prodigy', 'mock'}:
            raise ValueError('unsupported assay backend')
        staging = destination.with_name(destination.name + '.staging-' + uuid4().hex)
        staging.mkdir(parents=True)
        try:
            for rel, digest in record['files'].items():
                path = staging / rel
                if not path.resolve().is_relative_to(staging.resolve()):
                    raise ValueError('checkpoint path escapes destination')
                raw = (self.directory / 'objects' / digest).read_bytes()
                if hashlib.sha256(raw).hexdigest() != digest:
                    raise ValueError('checkpoint integrity mismatch')
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
            from tasks.minibinder.session_adapter import materialize
            materialize(staging, destination, record, new_session, backend)
            staging.rename(destination)
        except BaseException:
            shutil.rmtree(staging)
            raise
        return json.loads((destination / 'session-branch.json').read_text())


def run(root):
    root = Path(root).resolve()
    record = json.loads((root / 'session-runtime.json').read_text())
    args = argparse.Namespace(**decode(record['args']))
    args.out_dir = root
    rng_path = root / 'fork-rng.json'
    if rng_path.exists() and not (root/'fork-rng-restored.json').exists():
        saved = json.loads(rng_path.read_text())
        def tuples(value):
            return tuple(tuples(v) for v in value) if isinstance(value, list) else value
        random.setstate(tuples(saved['python']))
        if 'numpy' in saved:
            import numpy as np
            name, keys, pos, gaussian, cached = saved['numpy']
            np.random.set_state((name, np.array(keys, dtype='uint32'), pos, gaussian, cached))
        if 'torch_cpu' in saved:
            import torch
            torch.set_rng_state(torch.tensor(saved['torch_cpu'], dtype=torch.uint8))
        atomic_json_write(root/'fork-rng-restored.json', {'at':time.time()})
    if (root / 'hub-stop.json').exists():
        (root / 'hub-stop.json').unlink()
    atomic_json_write(root / 'hub-status.json', dict(state='running', pid=os.getpid(), updated_at=time.time()))
    try:
        if record['adapter'] == 'minibinder_research':
            from tasks.minibinder.bo.runtime.runner import run_campaign
            return run_campaign(args)
        from tasks.minibinder.core.campaign import run as campaign
        from tasks.minibinder.ldm_task.procedure import describe_ldm_task
        return campaign(args, describe_ldm_task(args))
    except BaseException as exc:
        state = 'needs_recovery' if (root/'llm-budget-exhausted.json').exists() else 'failed'
        atomic_json_write(root / 'hub-status.json', dict(state=state, error=str(exc), updated_at=time.time()))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('checkpoints', 'fork', 'run'):
        p = sub.add_parser(name)
        p.add_argument('--session', required=True, type=Path, help='session run directory')
        if name == 'fork':
            p.add_argument('--checkpoint', required=True)
            p.add_argument('--new-session', required=True)
            p.add_argument('--out-dir', type=Path, required=True)
            p.add_argument('--assay-backend', choices=('wet', 'prodigy', 'mock'), default='wet')
    args = parser.parse_args(argv)
    store = Checkpoints(args.session)
    if args.action == 'run':
        return run(args.session)
    result = store.list() if args.action == 'checkpoints' else store.fork(
        args.checkpoint, args.new_session, args.out_dir, args.assay_backend)
    if isinstance(result, list):
        result = [{k: r[k] for k in ('id', 'phase', 'round', 'created_at', 'adapter')} for r in result]
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
