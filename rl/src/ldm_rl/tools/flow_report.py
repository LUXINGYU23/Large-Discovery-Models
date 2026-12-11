"""Summarize the recorded flow-validation artifacts without modifying them."""

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from ldm_rl.tts.tree_weights import leaf_path, share_counts


def read(path):
    return json.loads(path.read_text())


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def size(path):
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob('*') if item.is_file())


def usage(calls):
    out = Counter()
    for row in calls:
        value = row['usage']
        out['calls'] += 1
        for field in ('input_tokens', 'output_tokens', 'total_tokens'):
            out[field] += value.get(field, 0)
        out['cached_tokens'] += value.get('cached_tokens', (value.get('input_tokens_details') or {}).get('cached_tokens', 0))
        out['reasoning_tokens'] += value.get('reasoning_tokens', (value.get('output_tokens_details') or {}).get('reasoning_tokens', 0))
    out['cache_fraction'] = out['cached_tokens'] / out['input_tokens'] if out['input_tokens'] else None
    return dict(out)




def main_growth(calls, previous_end):
    """Estimate added tokens, without treating compaction's context removal as negative growth."""
    growth, reset = 0, False
    for call in calls:
        used = call['usage']
        output = used.get('output_tokens', 0)
        if call['kind'].startswith('compaction_'):
            growth += output
            continue
        prefix = used.get('input_tokens', 0)
        if prefix >= previous_end:
            growth += prefix - previous_end
        else:
            reset = True
        growth += output
        previous_end = prefix + output
    return growth, previous_end, reset


def session_timing(nodes, calls, data_root=Path(".")):
    """Use Pi message timestamps; leaf session headers mark their fork time."""
    by_node = Counter(call['node_id'] for call in calls)
    mains = sorted((node for node in nodes if node['kind'] == 'main'), key=lambda n: n['round'])
    result = {}
    for node in nodes:
        files = list((data_root / node['session_dir'] / 'pi-session').glob('*.jsonl'))
        if len(files) != 1:
            continue
        entries = jsonl(files[0])
        if node['kind'] == 'main':
            starts = {}
            for entry in entries:
                if entry.get('type') != 'message' or entry['message']['role'] != 'user':
                    continue
                content = entry['message']['content']
                content = ''.join(part.get('text', '') for part in content) if isinstance(content, list) else content
                try:
                    payload = json.loads(content)
                except json.JSONDecodeError:
                    continue  # A continuation nudge is not a new main round.
                if isinstance(payload, dict) and 'round_index' in payload:
                    starts[payload['round_index']] = entry['timestamp']
            rounds = [main['round'] for main in mains]
            if set(starts) != set(rounds):
                continue
            index = rounds.index(node['round'])
            start = starts[rounds[index]]
            end = starts[rounds[index + 1]] if index + 1 < len(rounds) else None
        else:
            start, end = entries[0]['timestamp'], None
        segment = [entry for entry in entries if entry.get('timestamp') is not None
                   and entry['timestamp'] >= start and (end is None or entry['timestamp'] < end)]
        compactions = sum(entry['type'] == 'compaction' for entry in segment)
        messages = [entry for entry in segment if entry.get('type') == 'message']
        assistants = [entry for entry in messages if entry['message']['role'] == 'assistant']
        if len(assistants) != by_node[node['node_id']]:
            result[node['node_id']] = {'compactions': compactions, 'generation_including_wait_sec': None,
                                       'tool_elapsed_sec': None, 'calls': len(assistants)}
            continue
        generation = sum(datetime.fromisoformat(entry['timestamp']).timestamp()
                         - entry['message']['timestamp'] / 1000 for entry in assistants)
        tool_seconds, start_tool, end_tool = 0.0, None, None
        for entry in messages:
            role = entry['message']['role']
            timestamp = datetime.fromisoformat(entry['timestamp']).timestamp()
            if role == 'assistant':
                if start_tool is not None and end_tool is not None:
                    tool_seconds += end_tool - start_tool
                start_tool = timestamp if any(part.get('type') == 'toolCall'
                    for part in entry['message'].get('content', [])) else None
                end_tool = None
            elif role == 'toolResult' and start_tool is not None:
                end_tool = timestamp
        if start_tool is not None and end_tool is not None:
            tool_seconds += end_tool - start_tool
        result[node['node_id']] = {'compactions': compactions, 'generation_including_wait_sec': generation,
                                   'tool_elapsed_sec': tool_seconds, 'calls': len(assistants)}
    return result


def distribution(rows):
    values = [row['value'] for row in rows if row['value'] is not None]
    groups = defaultdict(list)
    for row in rows:
        groups[(row['snapshot_id'], row['group_id'])].append(row['value'])
    complete_groups = [v for v in groups.values() if v and all(x is not None for x in v)]
    return {
        'rows': len(rows), 'statuses': dict(Counter(row['status'] for row in rows)),
        'variance_population': statistics.pvariance(values) if values else None,
        'nonzero_fraction': sum(v != 0 for v in values) / len(values) if values else None,
        'exact_zero_fraction': sum(v == 0 for v in values) / len(values) if values else None,
        'all_zero_group_fraction': (sum(all(x == 0 for x in v) for v in complete_groups)
                                    / len(complete_groups) if complete_groups else None),
        'groups_complete': len(complete_groups),
    }


def summarize(root, index=None, *, case_id="dev_d085", run_id="flow", group_id="group", throttle_ratio=None):
    root = Path(root)
    campaign = root / 'campaigns' / case_id / run_id
    tables = root / 'tts_export' / case_id / run_id
    nodes, calls, leaves, rounds = [jsonl(tables / f'{name}.jsonl') for name in
                                    ('nodes', 'calls', 'leaves', 'rounds')]
    run = read(campaign / 'run.json') if (campaign / 'run.json').exists() else {}
    status = read(campaign / 'status.json') if (campaign / 'status.json').exists() else {}
    checkpoint = read(campaign / 'checkpoint.json') if (campaign / 'checkpoint.json').exists() else {}
    by_node = defaultdict(list)
    for row in calls:
        by_node[row['node_id']].append(row)
    label = ('flow-validation (post-diff, dev black-box)' if root.name.startswith('flow2-')
             else 'flow-validation (pre-diff, dev black-box)')
    result = {'label': label, 'data_root': str(root), 'case_id': case_id, 'run_id': run_id, 'group_id': group_id,
              'campaign': run, 'paths': {'campaign': str(campaign), 'tts_export': str(tables),
              'snapshots': str(root / 'snapshots'), 'episodes': str(root / 'episodes'),
              'groups': str(root / 'groups'), 'rewards': str(root / 'rewards' / f'{run_id}.jsonl')},
              'table_rows': {name: len(rows) for name, rows in zip(('nodes', 'calls', 'leaves', 'rounds'), (nodes, calls, leaves, rounds), strict=True)},
              'tts_usage': usage(calls), 'call_kinds': dict(Counter(c['kind'] for c in calls)),
              'leaf_status': dict(Counter(l['status'] for l in leaves)), 'rounds': []}
    result['campaign_status'] = {'status': status.get('status'), 'phase': status.get('phase'),
                                 'next_round': checkpoint.get('state', {}).get('next_round'),
                                 'budget_counters': status.get('budget', {}).get('counters')}
    exchanges = [row for index in (campaign / 'harness').rglob('provider_index.jsonl')
                 for row in jsonl(index) if row.get('type') == 'provider_exchange']
    attempts_file = campaign / 'gateway/attempts.jsonl'
    campaign_attempts = jsonl(attempts_file)
    result['tts_provider_attempts'] = {
        'count': len(campaign_attempts) if attempts_file.exists() else len(exchanges),
        'logical_calls': len(exchanges),
        'http_statuses': dict(Counter(str(row.get('status')) for row in campaign_attempts)) if attempts_file.exists()
        else dict(Counter(str(row['response']['status']) for row in exchanges)),
    }
    admissions = [a for leaf in leaves for a in leaf['admission']]
    result['main_status'] = dict(Counter(n['status'] for n in nodes if n['kind'] == 'main'))
    result['tts_admissions'] = {'reasons': dict(Counter(a['reason'] or 'accepted' for a in admissions)),
                                'total': len(admissions),
                                'unrepresentable_fraction': (sum(a['reason'] == 'unrepresentable' for a in admissions)
                                                             / len(admissions) if admissions else None),
                                'accepted_fraction': (sum(a['reason'] is None for a in admissions) / len(admissions)
                                                      if admissions else None)}
    retained = [leaf['leaf_id'] for leaf in leaves if leaf['status'] == 'ok']
    shares = share_counts(nodes, calls, retained)
    paths = [leaf_path(nodes, calls, leaf['leaf_id']) for leaf in leaves]
    weighted = Counter()
    for leaf_id in retained:
        for call_id in leaf_path(nodes, calls, leaf_id):
            weighted[call_id] += 1 / shares[call_id]
    main_ids = {c['call_id'] for n in nodes if n['kind'] == 'main' for c in by_node[n['node_id']]}
    result['tree_check'] = {'leaves_reaching_root': len(paths), 'leaves': len(leaves),
                            'retained_leaves': len(retained),
                            'main_calls_with_descendants': len(main_ids & shares.keys()),
                            'main_calls_without_descendants': len(main_ids - shares.keys()),
                            'max_weight_error': max((abs(weighted[i] - 1) for i in main_ids & shares.keys()),
                                                    default=None)}
    timings = session_timing(nodes, calls, root)
    events = jsonl(campaign / 'events.jsonl')
    previous_end = 0
    for row in rounds:
        t = row['round']
        current_nodes = [n for n in nodes if n['round'] == t]
        rcalls = [c for n in current_nodes for c in by_node[n['node_id']]]
        main = next((n for n in current_nodes if n['kind'] == 'main'), None)
        main_calls = sorted(by_node[main['node_id']], key=lambda c: c['seq']) if main else []
        prefixes = [c['usage'].get('input_tokens', 0) for c in main_calls]
        growth, end, reset = main_growth(main_calls, previous_end) if main_calls else (None, None, False)
        inspected = [timings[n['node_id']] for n in current_nodes if n['node_id'] in timings]
        timed = [entry for entry in inspected if entry['generation_including_wait_sec'] is not None]
        round_leaves = [leaf for leaf in leaves if leaf['round'] == t]
        round_admissions = [a for leaf in round_leaves for a in leaf['admission']]
        # Branch snapshots and per-turn provider data; shared campaign files are not apportioned.
        paths_for_size = [campaign / 'harness/branches' / f'round_{t + 1:04d}',
                          campaign / 'harness/main/sessions/main_research/turns' / f'main_round_{t + 1:04d}',
                          campaign / 'inputs' / f'r{t}', campaign / 'gp' / f'r{t}.json',
                          campaign / 'receipts' / f'r{t + 1}.jsonl']
        round_events = [event for event in events if event.get('iteration') == t]
        def event_time(name, round_events=round_events):
            return next((event['timestamp_unix'] for event in round_events if event['event_type'] == name), None)
        expanded, selected = event_time('reservoir_expanded'), event_time('candidates_selected')
        prior = [event['timestamp_unix'] for event in events
                 if event['event_type'] == 'campaign_started' or
                 (event['event_type'] == 'candidate_evaluated' and event.get('iteration', -1) < t)]
        started = max(prior) if prior else None
        evaluated = [event['timestamp_unix'] for event in round_events if event['event_type'] == 'candidate_evaluated']
        result['rounds'].append({'round': t, 'usage': usage(rcalls), 'main_usage': usage(main_calls),
            'timed_nodes': len(timed), 'nodes': len(current_nodes),
            'generation_including_wait_sec': sum(v['generation_including_wait_sec'] for v in timed),
            'tool_elapsed_sec': sum(v['tool_elapsed_sec'] for v in timed),
            'expansion_wall_sec': expanded - started if expanded is not None and started is not None else None,
            'round_wall_sec': max(evaluated) - started if evaluated and started is not None else None,
            'selection_wall_sec': selected - expanded if selected is not None and expanded is not None else None,
            'evaluation_wall_sec': max(evaluated) - selected if evaluated and selected is not None else None,
            'main_new_tokens_estimate': growth, 'main_prefix_shrink': reset,
            'main_prefix_max_tokens': max(prefixes, default=None),
            'main_prefix_median_tokens': statistics.median(prefixes) if prefixes else None,
            'compaction_calls': sum(c['kind'].startswith('compaction_') for c in rcalls),
            'compaction_events': sum(entry['compactions'] for entry in inspected),
            'compaction_nodes_inspected': len(inspected),
            'leaf_status': dict(Counter(l['status'] for l in round_leaves)),
            'admissions': dict(Counter(a['reason'] or 'accepted' for a in round_admissions)),
            'pool_size': len(row['pool']), 'selected': row['selected'], 'gp_available': row['gp_available'],
            'attributed_disk_bytes': sum(size(p) for p in paths_for_size)})
        if end is not None:
            previous_end = end
    result['thinking'] = {
        'calls_with_reasoning': sum(bool(c['output']['reasoning']) for c in calls),
        'calls_with_reasoning_in_request': sum(
            any(item.get('type') == 'reasoning' and any(part.get('type') == 'reasoning_text' and part.get('text')
                for part in item.get('content', []))
                for item in read(root / c['request_path']).get('input', [])) for c in calls),
    }
    from ldm_rl.index import SqliteIndex

    local_index = root / 'index/ldmrl.sqlite'
    snapshots = (index.query('snapshots') if index is not None else
                 SqliteIndex(local_index).query('snapshots') if local_index.exists() else
                 jsonl(root / 'snapshots/index.jsonl'))
    result['snapshots'] = [row for row in snapshots
                           if row['snapshot_id'].startswith(f'{case_id}/{run_id}/') and row.get('gp_available', True)]
    records = [read(p) for p in sorted((root / 'episodes' / run_id).rglob('record.json'))
               if p.parent.parent.name == group_id]
    for record in records:
        record['disk_bytes'] = size(root / record['episode_id'])
        record['call_usage'] = usage(jsonl(root / record['calls']))
    result['episodes'] = records
    result['episode_status'] = dict(Counter(r['status'] for r in records))
    result['queue_wait_sec'] = sum(r.get('usage', {}).get('queue_wait_sec', 0) for r in records)
    result['throttle_ratio'] = throttle_ratio
    episode_admissions = [a for record in records for a in record['admission']]
    result['episode_admissions'] = {
        'reasons': dict(Counter(a['reason'] or 'accepted' for a in episode_admissions)),
        'total': len(episode_admissions),
        'unrepresentable_fraction': (sum(a['reason'] == 'unrepresentable' for a in episode_admissions)
                                     / len(episode_admissions) if episode_admissions else None),
    }
    episode_exchanges = []
    logical_calls = 0
    for record in records:
        proxy = root / record['episode_id'] / 'raw/proxy'
        logical = jsonl(proxy / 'index.jsonl')
        attempts = jsonl(proxy / 'attempts.jsonl')
        logical_calls += len(logical)
        episode_exchanges.extend(attempts if (proxy / 'attempts.jsonl').exists() else logical)
    result['episode_provider_attempts'] = {'count': len(episode_exchanges), 'logical_calls': logical_calls,
        'http_statuses': dict(Counter(str(entry.get('status')) for entry in episode_exchanges)),
        'errors': sum(bool(entry.get('error')) for entry in episode_exchanges),
        'error_types': dict(Counter(entry['error'] for entry in episode_exchanges if entry.get('error'))),
        'truncated': sum(record['usage']['truncated'] for record in records)}
    result['episode_call_kinds'] = dict(Counter(c['kind'] for r in records for c in jsonl(root / r['calls'])))
    result['episode_usage'] = usage([c for r in records for c in jsonl(root / r['calls'])])
    rewards = [row for row in jsonl(root / 'rewards' / f'{run_id}.jsonl') if row.get('group_id') == group_id]
    result['reward_distribution'] = {kind: distribution([r for r in rewards if r['type'] == kind])
        for kind in ('qei_single', 'qei_marginal', 'measured_attribution')}
    grouped_rewards = defaultdict(list)
    for row in rewards:
        grouped_rewards[(row['snapshot_id'], row['group_id'], row['type'])].append(row)
    result['reward_groups'] = [
        {'snapshot_id': snapshot_id, 'group_id': gid, 'type': kind, **distribution(group)}
        for (snapshot_id, gid, kind), group in sorted(grouped_rewards.items())
    ]
    closes = [close for p in sorted((root / 'groups' / run_id).rglob('close.json'))
              if (close := read(p)).get('group_id', p.parent.name) == group_id]
    for close in closes:
        measured = [r for r in rewards if r['type'] == 'measured_attribution'
                    and r['snapshot_id'] == close['snapshot_id'] and r['group_id'] == close['group_id']
                    and r['status'] in ('ok', 'no_measurement')]
        incumbent = measured[0]['incumbent'] if measured else None
        expected = sum(max(v - incumbent, 0) for v in close['Y_t'].values()) if incumbent is not None else 0
        close['total_improvement'] = expected if close['status'] == 'complete' and incumbent is not None else None
        close['conservation_difference'] = (math.fsum(r['value'] for r in measured) - expected
                                            if close['status'] == 'complete' else None)
        close['pool_to_k'] = len(close['C_t']) / close['selector_config']['k']
    result['group_closes'] = closes
    result['campaign_disk_bytes'] = size(campaign)
    result['truncated_tts_calls'] = sum(c.get('stop_reason') == 'length' for c in calls)
    return result




def batch2_checks(data):
    snapshot_ids = {row['snapshot_id'] for row in data['snapshots']}
    paths = defaultdict(set)
    for record in data['episodes']:
        episode = record['episode_id']
        for snapshot_id in snapshot_ids:
            prefix = f"episodes/{data.get('run_id', 'flow')}/{snapshot_id}/{data.get('group_id', 'group')}/"
            if episode.startswith(prefix):
                paths[snapshot_id].add(episode[len(prefix):].split('-', 1)[0])
                break
    target_group = data.get('group_id', 'group')
    closed = {close['snapshot_id'] for close in data['group_closes']
              if close['status'] == 'complete' and close.get('group_id', target_group) == target_group}
    reward_types = defaultdict(set)
    for group in data['reward_groups']:
        if group.get('group_id', target_group) == target_group:
            reward_types[group['snapshot_id']].add(group['type'])
    return {
        'campaign_completed_20_rounds': (data['campaign'].get('rounds') == 20
            and data['campaign_status']['status'] == 'completed'
            and data['campaign_status']['next_round'] == 20 and len(data['rounds']) == 20),
        'four_tables_and_eligible_snapshots': bool(snapshot_ids) and all(data['table_rows'].values()),
        'four_paths_per_snapshot': bool(snapshot_ids) and all(len(paths[snapshot]) == 4 for snapshot in snapshot_ids),
        'all_groups_closed': bool(snapshot_ids) and closed == snapshot_ids,
        'three_reward_types_per_group': bool(snapshot_ids) and all(
            reward_types[snapshot] == {'qei_single', 'qei_marginal', 'measured_attribution'}
            for snapshot in snapshot_ids),
    }


def markdown(data, comparison=None):
    def value(obj):
        return json.dumps(obj, ensure_ascii=False, sort_keys=True)

    if 'pre-diff' in data['label']:
        title = 'Flow validation (pre-diff, dev black-box)'
        notes = ['Development integration data only; not formal SFT data.', '',
            'Known pre-diff limitation (lead decision D038): in this base, the Episode container runs as',
            'root and permissions alone do not make `/workspace/inputs` read-only. The diff C fix belongs',
            'to X1RUN; these results do not establish parity with the TTS read-only mount.', '',
            'The task text used for this run predates the EPINT correction: it did not state that',
            '`entrainment_gate` must be a three-element array. The separately reported',
            '`unrepresentable` fractions were observed with that old description; the cause of',
            'each individual rejection has not been established here.', '']
    else:
        title = 'Flow2 validation (post-diff, dev black-box)'
        notes = ['Development black-box validation on one case; student sampling and the second case',
                 'are outside this run. The old run used the earlier task description and pre-diff harness.', '']
    lines = [f'# {title}', '', *notes, f"Data root: `{data['data_root']}`", '', '## Artifacts', '']
    lines.extend(f'- {name}: `{path}`' for name, path in data['paths'].items())
    lines.extend(['', '## Campaign', '',
        f"- Configuration and execution metadata: {value({key: val for key, val in data['campaign'].items() if key != 'alignment'})}",
        f"- Campaign status, completed-round checkpoint and scoring counters: {value(data['campaign_status'])}",
        '- Full alignment and guest configuration are recorded in the campaign `run.json`.',
        f"- Successful exported calls and token usage: {value(data['tts_usage'])}",
        (f"- Provider attempts: {value(data['tts_provider_attempts'])}; call kinds: {value(data['call_kinds'])}; "
        f"incomplete responses among exported calls: {data['truncated_tts_calls']}"),
        (f"- Main statuses: {value(data['main_status'])}; leaf statuses: {value(data['leaf_status'])}; "
        f"admissions: {value(data['tts_admissions'])}"),
        f"- Tree paths and 1/k check: {value(data['tree_check'])}",
        f"- Reasoning text: {value(data['thinking'])}",
        f"- Campaign directory bytes: {data['campaign_disk_bytes']}", '',
        'Each row below is read from the four exported tables, campaign events and recorded files.',
        'Main G sums observed output tokens and positive input growth between normal calls. When',
        'input falls below the preceding input plus output, the unobservable growth is omitted.',
        'This can reflect reasoning replay as well as compression; G is an estimate. Disk bytes cover that round’s branch,',
        'main turn, input, GP and receipts, and exclude shared files. Selection/evaluation times use event',
        'timestamps. Round and expansion start at campaign start or the preceding evaluation event;',
        'Compaction counts are Pi session events; compaction calls are model requests, which can be two per event.',
        'Pi timestamps also give summed generation elapsed (including provider wait) and tool elapsed',
        'across nodes. Parallel leaf times overlap; provider wait cannot be separated from generation.', '',
        '| Round | Calls / input / output / reasoning / cached | Main G; max / median prefix | Compactions / calls / nodes inspected | Leaf status; admissions | Pool; selected | Disk bytes | Round / expansion / selection / evaluation seconds | Generation including wait / tools (summed node seconds; nodes timed) |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- |'])
    for row in data['rounds']:
        u = row['usage']
        lines.append(f"| {row['round']} | {u.get('calls', 0)} / {u.get('input_tokens', 0)} / "
                     f"{u.get('output_tokens', 0)} / {u.get('reasoning_tokens', 0)} / {u.get('cached_tokens', 0)} | "
                     f"{row['main_new_tokens_estimate']}{' (input shrink)' if row['main_prefix_shrink'] else ''}; "
                     f"{row['main_prefix_max_tokens']} / "
                     f"{row['main_prefix_median_tokens']} | {row['compaction_events']} / {row['compaction_calls']} / "
                     f"{row['compaction_nodes_inspected']}/{row['nodes']} | "
                     f"{value(row['leaf_status'])}; {value(row['admissions'])} | {row['pool_size']}; "
                     f"{len(row['selected']) if row['selected'] is not None else None} | "
                     f"{row['attributed_disk_bytes']} | {row['round_wall_sec']} / {row['expansion_wall_sec']} / "
                     f"{row['selection_wall_sec']} / {row['evaluation_wall_sec']} | "
                     f"{row['generation_including_wait_sec']} / {row['tool_elapsed_sec']} "
                     f"({row['timed_nodes']}/{row['nodes']}) |")
    lines.extend(['', '## Snapshots and episodes', '',
        f"- Eligible snapshot index: {value(data['snapshots'])}",
        f"- Episode statuses: {value(data['episode_status'])}; admissions: {value(data['episode_admissions'])}",
        f"- Episode queue wait seconds: {data['queue_wait_sec']}; throttle ratio (current deployment): {data['throttle_ratio']}",
        f"- Episode provider attempts: {value(data['episode_provider_attempts'])}",
        '  Attempts without a complete provider response have no confirmed token usage in these sums.',
        f"- Episode call kinds: {value(data['episode_call_kinds'])}; usage: {value(data['episode_usage'])}",
        '', '| Episode | Status / failure | Calls, truncation, token and timing usage | Disk bytes |',
        '| --- | --- | --- | --- |'])
    for ep in data['episodes']:
        lines.append(f"| `{ep['episode_id']}` | {ep['status']} / {ep['failure']} | "
                     f"{value(ep['usage'])}; token detail={value(ep['call_usage'])} | {ep['disk_bytes']} |")
    lines.extend(['', '## Rewards and group closure', '',
                  'Variance is population variance within each snapshot group; fractions exclude null values.', ''])
    for kind, stats in data['reward_distribution'].items():
        overview = {key: item for key, item in stats.items() if key != 'variance_population'}
        lines.append(f'- {kind} (all groups; fractions and statuses): {value(overview)}')
    for group in data['reward_groups']:
        lines.append(f"- `{group['snapshot_id']}` / {group['type']}: {value(group)}")
    for close in data['group_closes']:
        lines.append(f"- `{close['snapshot_id']}`: status={close['status']}, pool={len(close['C_t'])}, "
                     f"k={close['selector_config']['k']}, pool/k={close['pool_to_k']}, "
                     f"selected={len(close['X_t'])}, measured={len(close['Y_t'])}, "
                     f"receipt statuses={value(dict(Counter(r['status'] for r in close['receipts'].values())))}, "
                     f"total improvement={close['total_improvement']}, conservation difference={close['conservation_difference']}.")
    if comparison is not None:
        def comparable(run):
            rounds = len(run['rounds'])
            episodes = len(run['episodes'])
            return {'rounds_exported': rounds, 'snapshots': len(run['snapshots']),
                    'episode_records': episodes, 'campaign_calls_per_round':
                    run['tts_usage'].get('calls', 0) / rounds if rounds else None,
                    'campaign_input_tokens_per_round':
                    run['tts_usage'].get('input_tokens', 0) / rounds if rounds else None,
                    'campaign_output_tokens_per_round':
                    run['tts_usage'].get('output_tokens', 0) / rounds if rounds else None,
                    'episode_calls_per_record':
                    run['episode_usage'].get('calls', 0) / episodes if episodes else None,
                    'tts_admissions': run['tts_admissions'], 'episode_admissions': run['episode_admissions'],
                    'reward_distribution': {kind: {key: val for key, val in stats.items()
                                                   if key != 'variance_population'}
                                            for kind, stats in run['reward_distribution'].items()}}
        lines.extend(['', '## Batch 2 checks and FLOW comparison', '',
            f"- Technical checks for this development case: {value(batch2_checks(data))}",
            f"- Completed exported rounds: {len(data['rounds'])} / {data['campaign'].get('rounds')}.",
            f"- Four tables: {value(data['table_rows'])}; usable starting points: {len(data['snapshots'])}.",
            f"- Snapshot groups closed: {len(data['group_closes'])}; expected: {len(data['snapshots'])}.",
            f"- Groups with measurements but zero total improvement: {sum(bool(c['Y_t']) and c['total_improvement'] == 0 for c in data['group_closes'])}.",
            f"- Measured reward distribution: {value({key: val for key, val in data['reward_distribution']['measured_attribution'].items() if key != 'variance_population'})}.",
            f"- Compaction events by round: {value({str(r['round']): r['compaction_events'] for r in data['rounds'] if r['compaction_events']})}.",
            f"- Compaction requests by round: {value({str(r['round']): r['compaction_calls'] for r in data['rounds'] if r['compaction_calls']})}.",
            f"- FLOW baseline (`{comparison['data_root']}`): {value(comparable(comparison))}",
            f"- FLOW2: {value(comparable(data))}",
            '- Rates use submitted positions; token and call rates use the same denominators in both runs.',
            '  Groups have different reward scales, so pooled reward variance is not a cross-run comparison.', ''])
    lines.extend(['', 'Unknown or pending evaluations are not retried automatically. Null values indicate',
                  'unavailable measurements; an empty list does not establish a passing criterion.', ''])
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_root', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--deploy', type=Path)
    parser.add_argument('--case-id', default='dev_d085')
    parser.add_argument('--run-id', default='flow')
    parser.add_argument('--group-id', default='group')
    parser.add_argument('--markdown', action='store_true')
    parser.add_argument('--comparison-root', type=Path)
    args = parser.parse_args()
    index = None
    throttle_ratio = None
    if args.deploy:
        from ldm_rl.scheduler.runtime import open_deployment

        ctx, _ = open_deployment(args.deploy)
        if ctx.data_root != args.data_root.resolve():
            parser.error("data_root differs from deployment")
        index = ctx.index
        throttle_ratio = ctx.deploy.get("scheduler", {}).get("throttle_ratio", 0.2)
    data = summarize(args.data_root, index=index, case_id=args.case_id, run_id=args.run_id, group_id=args.group_id,
                     throttle_ratio=throttle_ratio)
    comparison = summarize(args.comparison_root, case_id=args.case_id, run_id=args.run_id, group_id=args.group_id) if args.comparison_root else None
    report = markdown(data, comparison) if args.markdown else json.dumps(data, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        args.output.write_text(report)
    else:
        print(report, end='')


if __name__ == '__main__':
    main()
