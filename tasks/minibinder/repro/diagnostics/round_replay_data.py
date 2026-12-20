"""Immutable temporal manifests. This module cannot create evaluation requests."""
import collections
import hashlib
import json
import math
from pathlib import Path

from tasks.minibinder.bo.modeling.observations import assay_history_row
from tasks.minibinder.repro.diagnostics.kernel_factorial import CHANNEL_MODELS, SEQUENCE_KERNELS
from tasks.minibinder.repro.diagnostics.kernel_benchmark import save
from tasks.minibinder.repro.diagnostics.round_replay_model import DEFAULT_FIT

VERSION = 'round-replay-full-observation-v1'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def scope(p):
    """Cohorts include full assay settings, separately keyed by channel below."""
    if not p.get('provider') or not p.get('version') or not p.get('config', {}).get('fingerprint'):
        raise ValueError('unknown scoring protocol')
    return digest(p)


def normalized(row):
    if row.get('outcome') != 'valid' or row.get('state') != 'SUCCEEDED':
        return None
    ch = row['channel']
    if ch == 0:
        value = row.get('compute_score')
        if value is None or not math.isfinite(float(value)):
            return None
        val, lo, hi = float(value), None, None
    else:
        _, _, val, lo, hi = assay_history_row(0, row['sequence'],
            'supernatant_binding' if ch == 1 else 'purified_affinity', row['measurement'])
        val, lo, hi = [float(x) if math.isfinite(x) else None for x in (val, lo, hi)]
    return dict(id=row['id'], sequence=row['sequence'], channel=ch, value=val, lower=lo, upper=hi,
                protocol=scope(row['protocol']), source_session=row.get('session'),
                source_round=row.get('actual_round',row['round']), unordered_at_freeze=row.get('unordered_at_freeze', False),
                repeat_id=row.get('repeat_id', 0), measurement_id=row.get('measurement_id'),
                measurement=row.get('measurement'))


def deduplicate(rows, audit, part):
    out, seen = [], set()
    for row in rows:
        # A deterministic simulator replicate is reused across request IDs. A
        # genuinely different replicate/measurement identifier remains separate.
        identity = (row['measurement_id'] or (row['sequence'], row['channel'], row['protocol'], row['repeat_id']))
        if identity in seen:
            audit.append(dict(id=row['id'], reason='reused independent measurement', part=part))
            continue
        seen.add(identity)
        out.append(row)
    return out


def build_manifest(source, destination, *, seeds=(42, 43), settings=None, thresholds=(10., 100.),
                   sequence_kernels=None, channel_models=None):
    from tasks.minibinder.repro.diagnostics.kernel_benchmark import GATED_SUBSETS
    kernels = tuple(SEQUENCE_KERNELS if sequence_kernels is None else sequence_kernels)
    models = tuple(CHANNEL_MODELS if channel_models is None else channel_models)
    if not kernels or len(set(kernels)) != len(kernels) or set(kernels) - (set(SEQUENCE_KERNELS) | set(GATED_SUBSETS)):
        raise ValueError('invalid or duplicate sequence kernel selection')
    if not models or len(set(models)) != len(models) or set(models) - set(CHANNEL_MODELS):
        raise ValueError('invalid or duplicate channel model selection')
    root = Path(destination); root.mkdir(parents=True, exist_ok=True)
    exported = json.loads(Path(source).read_text(encoding='utf8'))
    episodes, excluded, jobs, cells = [], list(exported['exclusions']), {}, []
    cfg = {**DEFAULT_FIT, **(settings or {})}
    all_protocols = {}
    # Protocol inventory may inspect metadata of later nodes, never their labels.
    for ep in exported['episodes']:
        for r in ep['train'] + ep['test']:
            if r.get('protocol', {}).get('provider'):
                all_protocols[digest(r['protocol'])] = r['protocol']
    for original in sorted(exported['episodes'], key=lambda e: (e['session'], e['round'])):
        audit = []
        try:
            channel = original['target_channel']; number = original['round']
            if channel != (1 if number <= 3 else 2) or not original.get('cutoff'):
                raise ValueError('invalid round/cutoff')
            test, train = [], []
            for part, dest in [('test', test), ('train', train)]:
                for r in original[part]:
                    if part == 'train' and r['channel'] != 0 and r['round'] >= number:
                        raise ValueError('future wet label in frozen history')
                    n = normalized(r)
                    if n is None:
                        audit.append(dict(id=r['id'], reason='failed or unavailable', part=part))
                    else:
                        dest.append(n)
            train = deduplicate(train, audit, 'train'); test = deduplicate(test, audit, 'test')
            if not test:
                raise ValueError('no valid test measurements')
            if set(r['id'] for r in train) & set(r['id'] for r in test):
                raise ValueError('test measurement in training')
            channel_protocols = {str(c): sorted({r['protocol'] for r in train+test if r['channel'] == c}) for c in range(3)}
            if any(len(p) > 1 for p in channel_protocols.values()):
                raise ValueError('multiple scoring protocols within a channel at node')
            wet_protocols = [all_protocols[r['protocol']] for r in train+test if r['channel'] != 0]
            if len({(p['provider'], p['version'], p['config']['fingerprint']) for p in wet_protocols}) != 1:
                raise ValueError('incompatible inherited wet scoring protocol')
            counts = collections.Counter(r['channel'] for r in train)
            if counts[1] > min(number-1, 3)*32 or counts[2] > max(number-4, 0)*32:
                raise ValueError('history exceeds six-round protocol quotas')
            # Fixed representation context across every ablation: all visible
            # receipt sequence identities plus the already frozen test list.
            sequences = sorted({r['sequence'] for r in train+test})
            index = {s: i for i, s in enumerate(sequences)}
            for r in train+test:
                r['index'] = index[r['sequence']]
            eid = digest([original['session'], number, original['cutoff']])[:20]
            ep = dict(id=eid, session=original['session'], round=number, target_channel=channel,
                      cutoff=original['cutoff'], evidence=original['evidence'],
                      visibility_basis=original['visibility_basis'], sequences=sequences,
                      context_hash=digest(sequences), train=train, test=test,
                      channel_protocols=channel_protocols, exclusions=audit,
                      scoring_family=wet_protocols[0]['provider'])
            episodes.append(ep)
        except (ValueError, KeyError, TypeError) as error:
            excluded.append(dict(session=original['session'], round=original['round'], reason=str(error)))
            continue
        cs = [r for r in train if r['channel'] == 0]
        conditions = [('B', [1], 0), ('B+C32', [1], 32), ('B+C64', [1], 64)] if channel == 1 else [
            ('Q', [2], 0), ('Q+B', [1,2], 0), ('Q+C32', [2], 32), ('Q+C64', [2], 64),
            ('Q+B+C32', [1,2], 32), ('Q+B+C64', [1,2], 64)]
        for condition, allowed, limit in conditions:
            if limit and len(cs) > limit and any(r['unordered_at_freeze'] for r in cs):
                excluded.append(dict(session=ep['session'], round=number, condition=condition,
                                     reason='cannot recover ordered compute prefix'))
                continue
            selected = [r for r in train if r['channel'] in allowed] + cs[:limit]
            for model in models:
                effective = [r for r in selected if r['channel'] == channel] if model == 'independent' else selected
                for kernel in kernels:
                    for seed in seeds:
                        fit_rows = [[r['index'], r['channel'], r['value'], r['lower'], r['upper']] for r in effective]
                        config = dict(version=VERSION, context_hash=ep['context_hash'], model=model, kernel=kernel,
                                      target=channel, seed=seed, settings=cfg, train=fit_rows,
                                      predict_indices=[r['index'] for r in test])
                        # Test labels and ablation names cannot affect model-cache identity.
                        identity = config if fit_rows else dict(version=VERSION, prior_only=True,
                            target=channel, context_hash=ep['context_hash'], predict_indices=config['predict_indices'])
                        jid = digest(identity)[:24]
                        jobs.setdefault(jid, dict(id=jid, **config))
                        cells.append(dict(episode=eid, job=jid, condition=condition, model=model, kernel=kernel,
                                          seed=seed, counts={str(c): sum(r['channel']==c for r in selected) for c in range(3)},
                                          selected_ids=[r['id'] for r in selected],
                                          has_compute_evidence=bool(limit and cs)))
    sessions = collections.defaultdict(list)
    for e in episodes:
        sessions[e['session']].append(e['round'])
    manifest = dict(version=VERSION, source_design_version=exported['version'],
                    source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
                    thresholds_nm=list(thresholds), fit_settings=cfg, seeds=list(seeds),
                    episodes=episodes, cells=cells, jobs=list(jobs.values()), exclusions=excluded,
                    sessions={s: dict(rounds=sorted(rs), complete=sorted(rs)==list(range(1,7))) for s,rs in sessions.items()},
                    protocols=all_protocols)
    manifest['manifest_sha256'] = digest(manifest)
    path = root/'manifest.json'
    if path.exists() and json.loads(path.read_text(encoding='utf8')) != manifest:
        raise ValueError('immutable manifest differs; choose a new output directory')
    save(path, manifest)
    return manifest
