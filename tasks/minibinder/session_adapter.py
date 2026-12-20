"""Public-state checkpoint adapters for Pure Agent and Research LDM."""
from dataclasses import asdict
import json
from pathlib import Path
import time

from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.session import Checkpoints, decode, encode

STATE_FILES = ('hub-tools.json', 'hit-objective.json', 'llm-budget.json',
               'research-progress.json', 'experiment-settings.json', 'hub-readouts.json',
               'inherited-observations.json', 'session-branch.json', 'gp-checkpoint.pt', 'agent-tools.jsonl',
               'provider-configuration.json', 'benchmark-context.json', 'protein-design-interface.json')
STATE_DIRS = ('research', 'research-agent', 'research-decisions', 'research-candidates', 'session-inputs')


def initialize(args, adapter):
    root = args.out_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manager = Checkpoints(root)
    if not (root / 'session-runtime.json').exists():
        # Freeze public configuration inputs; credentials remain external references.
        import copy
        frozen = copy.copy(args)
        for key in ('experiment_settings', 'bo_event_log'):
            vars(frozen).pop(key, None)  # Derived contract/callback rebuilt by the runner.
        for key in ('schedule', 'candidates', 'features', 'agent_profile', 'bo_prior_matrix'):
            value = getattr(args, key, None)
            if isinstance(value, (str, Path)) and value and Path(value).is_file():
                raw = Path(value).read_bytes()
                if key == 'agent_profile':
                    profile = json.loads(raw)
                    if any(k in profile for k in ('api_key', 'token', 'password')):
                        raise ValueError('checkpointable profiles must reference an external credential file')
                    from ldm_tts.harness.compaction import freeze_compaction_reference
                    profile = freeze_compaction_reference(profile, value, root/'session-inputs')
                    raw = json.dumps(profile, ensure_ascii=False, indent=2).encode('utf-8')
                target = root / 'session-inputs' / (key + Path(value).suffix)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
                setattr(frozen, key, target)
        manager.initialize(frozen, adapter)
    return manager


def members(root):
    root = Path(root)
    result = [root / name for name in STATE_FILES if (root / name).is_file()]
    result += list(root.glob('round-*-agent-*.json'))
    for name in STATE_DIRS:
        directory = root / name
        if directory.exists():
            result.extend(p for p in directory.rglob('*') if p.is_file()
                          and not p.name.endswith(('.lock', '.sock', '.log', '.pid'))
                          and '__pycache__' not in p.parts)
    return result


def capture(manager, number, phase, *, observations=(), state=None, suffix=''):
    saved = dict(state or {})
    if observations:
        saved['observations'] = [asdict(o) for o in observations]
    node = f'round-{number:02d}-{phase}' + (f'-{suffix}' if suffix else '')
    return manager.save(node, phase=phase, round_number=number,
                        files=members(manager.root), state=saved)


def branch(root):
    p = Path(root) / 'session-branch.json'
    return json.loads(p.read_text()) if p.exists() else {}


def inherited_observations(root):
    from ldm_tts.async_runtime.ledger import observation_from_json
    p = Path(root) / 'inherited-observations.json'
    return [observation_from_json(json.dumps(o)) for o in json.loads(p.read_text())] if p.exists() else []


def metadata(root):
    b = branch(root)
    value = {'lineage': b, 'assay_backend': b['assay_backend']} if b else {}
    routing = Path(root)/'hub-routing.json'
    if routing.exists():
        version = json.loads(routing.read_text(encoding='utf-8'))['routing_version']
        if type(version) is not int or version < 1:
            raise ValueError('invalid frozen Hub routing version')
        value['routing_version'] = version
    return value


def fork_sources(root, fallback=None):
    from ldm_tts.harness.pi import PiForkSource
    path = Path(root) / 'session-fork-sources.json'
    if not path.exists():
        return fallback or {}
    return {k: PiForkSource(v['sessionSha256'], v['workspaceSha256'], v['historyCursor'])
            for k, v in json.loads(path.read_text()).items()}


def fork_harnesses(root):
    """Create native Pi forks, rather than reuse a different campaign's manifest."""
    from ldm_tts.harness.research_store import snapshot_fork
    manifests = list(root.rglob('manifest.json'))
    for path in sorted(manifests, key=lambda p: len(p.parts), reverse=True):
        if any(part.startswith('parent-state') for part in path.parts):
            continue
        try:
            manifest = json.loads(path.read_text())
        except (ValueError, OSError):
            continue
        if 'initializationSha256' not in manifest:
            continue
        pool = path.parent
        sources = {}
        commits = [json.loads(p.read_text()) for p in (pool/'turns').glob('*/turn_committed.json')]
        for profile in (pool/'sessions').iterdir():
            sessions = sorted((profile/'pi-session').glob('*.jsonl'))
            if len(sessions) != 1:
                raise ValueError('expected one native conversation at the checkpoint')
            cursor = max((c['historyToSeq'] for c in commits if c['profileId'] == profile.name), default=0)
            prior = profile/'fork.json'
            if prior.exists():
                cursor = max(cursor, json.loads(prior.read_text())['historyCursor'])
            target = pool/'session-fork-staging'/profile.name
            sources[profile.name] = snapshot_fork(sessions[0], profile/'workspace', target, cursor).to_dict()
        from uuid import uuid4
        archive = pool/('parent-state-' + uuid4().hex)
        archive.mkdir()
        for name in ('manifest.json', 'sessions', 'turns', 'fork-sources'):
            if (pool/name).exists():
                (pool/name).rename(archive/name)
        (pool/'session-fork-staging').rename(pool/'fork-sources')
        atomic_json_write(pool/'session-fork-sources.json', sources)


def materialize(staging, destination, record, new_session, backend):
    from ldm_tts.session import VERSION
    args = decode(record['runtime']['args'])
    old_root = Path(args['out_dir']).resolve()
    for key, value in list(args.items()):
        if isinstance(value, Path) and value.resolve().is_relative_to(old_root):
            args[key] = destination / value.resolve().relative_to(old_root)
    args.update(campaign_id=new_session, out_dir=destination, backend=backend, dry_run=False)
    if backend == 'wet':
        args['wait_seconds'] = None
    # Transient prior run configuration is reconstructed by the ordinary runner.
    observations = record['state'].get('observations', [])
    progress = staging / 'research-progress.json'
    completed = len(json.loads(progress.read_text())['completed_rounds']) if progress.exists() else (
        record['round'] if record['phase'] == 'feedback_ingested' else record['round'] - 1)
    old_branch = branch(staging)
    inherited_simulated = bool(old_branch.get('contains_simulated_history')) or (
        completed > 0 and record['runtime']['args'].get('backend') in {'prodigy', 'mock', 'dry'})
    lineage = dict(version=VERSION, parent_session=record['session_id'], checkpoint=record['id'],
        session_id=new_session, assay_backend=backend, state='paused', created_at=time.time(),
        completed_rounds=completed, contains_simulated_history=inherited_simulated,
        inherited_costs={}, inherited_source_root=str(old_root))
    artifacts = set(old_branch.get('inherited_design_artifacts', []))
    for visible in staging.rglob('design-visible.json'):
        for key, value in json.loads(visible.read_text()).items():
            if key.startswith('artifact:'):
                artifacts.add(key.removeprefix('artifact:'))
            else:
                artifacts.update(j['artifact_id'] for j in value.get('jobs', []) if j.get('artifact_id'))
    lineage['inherited_design_artifacts'] = sorted(artifacts)
    usage, seen_turns = {}, set()
    for turn in staging.rglob('turn_committed.json'):
        item = json.loads(turn.read_text())
        key = (item.get('sessionId'), item.get('profileId'), item.get('turnId'))
        if key in seen_turns:
            continue
        seen_turns.add(key)
        for name, count in item.get('usage', {}).get('tokens', {}).items():
            if isinstance(count, (int, float)):
                usage[name] = usage.get(name, 0) + count
    if usage:
        lineage['inherited_costs']['tokens'] = usage
    budget_path = staging / 'llm-budget.json'
    if budget_path.exists():
        budget = json.loads(budget_path.read_text())
        lineage['inherited_costs']['model_calls'] = len(budget.get('calls', {}))
        # Old authorizations cannot authorize new calls. No provider is called by fork.
        atomic_json_write(budget_path, dict(started_at=time.time(), calls={}, active_seconds=0))
    research_budget = staging / 'research-agent' / 'provider-budget.json'
    if research_budget.exists():
        old = json.loads(research_budget.read_text())
        lineage['inherited_costs']['model_calls'] = len(old.get('calls', {}))
        atomic_json_write(research_budget, dict(started_at=time.time(), calls={}, active_seconds=0))
    tools_path = staging / 'hub-tools.json'
    if tools_path.exists():
        tools = json.loads(tools_path.read_text())
        lineage['inherited_costs']['compute_requests'] = len(tools.get('jobs', {}))
        tools['inherited_jobs'] = {**tools.get('inherited_jobs', {}), **tools.get('jobs', {})}
        tools['jobs'] = {}
        tools['tool_jobs'] = {}
        atomic_json_write(tools_path, tools)
    if progress.exists():
        state = json.loads(progress.read_text())
        lineage['inherited_costs']['compute_attempts'] = state['compute_attempts']
        state['inherited_compute_attempts'] = state.get('inherited_compute_attempts', 0) + state['compute_attempts']
        state['compute_attempts'] = 0
        current = state.get('current') or {}
        for key in ('pending_c', 'pending_wet'):
            if key in current:
                if current[key]['ids'] or current[key]['results']:
                    raise ValueError('cannot fork a node containing live external requests')
        atomic_json_write(progress, state)
    atomic_json_write(staging / 'inherited-observations.json', observations)
    if record.get('rng'):
        atomic_json_write(staging/'fork-rng.json', record['rng'])
    atomic_json_write(staging / 'session-branch.json', lineage)
    atomic_json_write(staging / 'session-runtime.json', dict(version=VERSION, task='minibinder',
        adapter=record['adapter'], session_id=new_session, args=encode(args), code=record['runtime'].get('code', {})))
    fork_harnesses(staging)
    atomic_json_write(staging / 'hub-status.json', dict(state='paused', updated_at=time.time()))
