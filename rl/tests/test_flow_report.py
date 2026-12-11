import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from ldm_rl.tools.flow_report import (
    batch2_checks,
    distribution,
    main_growth,
    markdown,
    session_timing,
    summarize,
    usage,
)


def test_reward_distribution_excludes_pending_and_counts_group_zero():
    rows = [
        {'snapshot_id': 'a', 'group_id': 'g', 'status': 'ok', 'value': 0.0},
        {'snapshot_id': 'a', 'group_id': 'g', 'status': 'ok', 'value': 2.0},
        {'snapshot_id': 'b', 'group_id': 'g', 'status': 'no_measurement', 'value': 0.0},
        {'snapshot_id': 'c', 'group_id': 'g', 'status': 'pending', 'value': None},
    ]
    result = distribution(rows)
    assert result['variance_population'] == pytest.approx(8 / 9)
    assert result['nonzero_fraction'] == pytest.approx(1 / 3)
    assert result['exact_zero_fraction'] == pytest.approx(2 / 3)
    assert result['all_zero_group_fraction'] == 0.5
    assert result['groups_complete'] == 2


def test_usage_distinguishes_reasoning_and_cache():
    result = usage([{'usage': {'input_tokens': 100, 'output_tokens': 30,
                              'input_tokens_details': {'cached_tokens': 80},
                              'output_tokens_details': {'reasoning_tokens': 12}}}])
    assert result['calls'] == 1
    assert result['cache_fraction'] == 0.8
    assert result['reasoning_tokens'] == 12


def test_partial_run_does_not_invent_results(tmp_path):
    report = summarize(tmp_path)
    assert report['rounds'] == []
    assert report['snapshots'] == []
    assert report['tree_check']['max_weight_error'] is None
    assert report['reward_distribution']['measured_attribution']['exact_zero_fraction'] is None
    assert json.loads(json.dumps(report))['label'] == 'flow-validation (pre-diff, dev black-box)'


def test_unrepresentable_rate_counts_positions(tmp_path):
    tables = tmp_path / 'tts_export/dev_d085/flow'
    tables.mkdir(parents=True)
    (tables / 'nodes.jsonl').write_text(json.dumps({
        'node_id': 'leaf', 'parent_node_id': None, 'kind': 'leaf', 'session_dir': str(tmp_path),
    }) + '\n')
    (tables / 'leaves.jsonl').write_text(json.dumps({
        'leaf_id': 'leaf', 'status': 'ok', 'admission': [
            {'reason': None}, {'reason': 'unrepresentable'}, {'reason': 'invalid_candidate_file'},
            {'reason': 'unrepresentable'},
        ],
    }) + '\n')
    stats = summarize(tmp_path)['tts_admissions']
    assert stats['total'] == 4
    assert stats['unrepresentable_fraction'] == 0.5
    assert stats['accepted_fraction'] == 0.25


def test_session_timing_excludes_inherited_messages(tmp_path):
    session = tmp_path / 'pi-session'
    session.mkdir()
    entries = [
        {'type': 'session', 'timestamp': '2025-01-01T00:00:01Z'},
        {'type': 'message', 'timestamp': '2025-01-01T00:00:00Z',
         'message': {'role': 'assistant', 'timestamp': 1735689600000}},
        {'type': 'compaction', 'timestamp': '2025-01-01T00:00:00Z'},
        {'type': 'message', 'timestamp': '2025-01-01T00:00:02Z', 'message': {'role': 'user'}},
        {'type': 'compaction', 'timestamp': '2025-01-01T00:00:02Z'},
        {'type': 'message', 'timestamp': '2025-01-01T00:00:05Z',
         'message': {'role': 'assistant', 'timestamp': 1735689603000, 'content': [{'type': 'toolCall'}]}},
        {'type': 'message', 'timestamp': '2025-01-01T00:00:07Z', 'message': {'role': 'toolResult'}},
    ]
    (session / 'session.jsonl').write_text(''.join(json.dumps(entry) + '\n' for entry in entries))
    nodes = [{'node_id': 'leaf', 'kind': 'leaf', 'session_dir': str(tmp_path)}]
    assert session_timing(nodes, [{'node_id': 'leaf'}])['leaf'] == {
        'generation_including_wait_sec': 2.0, 'tool_elapsed_sec': 2.0, 'calls': 1, 'compactions': 1,
    }


def test_post_diff_comparison_marks_incomplete_runs(tmp_path):
    report = summarize(tmp_path / 'flow2-test')
    rendered = markdown(report, report)
    assert report['label'] == 'flow-validation (post-diff, dev black-box)'
    assert not any(batch2_checks(report).values())
    assert 'post-diff, dev black-box' in rendered
    assert 'Completed exported rounds: 0 / None' in rendered
    assert 'campaign_calls_per_round": null' in rendered
    assert 'pre-diff limitation' not in rendered


def test_watch_stops_only_the_matching_campaign_on_empty_pool(tmp_path):
    branch = tmp_path / 'campaigns/dev_d085/flow/harness/branches/round_0001'
    branch.mkdir(parents=True)
    (branch / 'leaves.json').write_text(json.dumps({'leaves': [
        {'status': 'ok', 'admission': []} for _ in range(4)
    ]}))
    target_env = {**os.environ, 'DATA_ROOT': str(tmp_path), 'LDM_RL_COMMIT': 'target-test-commit'}
    process = subprocess.Popen([sys.executable, '-'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               text=True, env=target_env)
    try:
        process.stdin.write('import time\nprint("ready", flush=True)\ntime.sleep(60)\n')
        process.stdin.close()
        assert process.stdout.readline().strip() == 'ready'
        watcher_env = {**target_env, 'LDM_RL_COMMIT': 'watcher-test-commit',
                       'FLOW_WATCH_COMMIT': 'target-test-commit'}
        script = Path(__file__).resolve().parents[1] / 'scripts/run_flow.sh'
        result = subprocess.run(['bash', str(script), 'watch'], env=watcher_env,
                                capture_output=True, text=True, timeout=10, check=False)
        assert result.returncode == 1
        assert 'SYSTEMIC_PROBLEM round_0001 infra=0 pool=0 matched_campaign_processes=1' in result.stdout
        assert process.wait(timeout=5) == -signal.SIGTERM
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)


def test_main_growth_does_not_count_compaction_as_negative_tokens():
    calls = [
        {'kind': 'normal', 'usage': {'input_tokens': 120, 'output_tokens': 10}},
        {'kind': 'compaction_history', 'usage': {'input_tokens': 130, 'output_tokens': 15}},
        {'kind': 'normal', 'usage': {'input_tokens': 40, 'output_tokens': 5}},
    ]
    assert main_growth(calls, 100) == (50, 45, True)


def test_main_round_timing_ignores_continuation_nudges(tmp_path):
    session = tmp_path / 'pi-session'
    session.mkdir()
    entries = [
        {'type': 'session', 'timestamp': '2025-01-01T00:00:00Z'},
        {'type': 'message', 'timestamp': '2025-01-01T00:00:01Z',
         'message': {'role': 'user', 'content': [{'text': '{"round_index": 0}'}]}},
        {'type': 'message', 'timestamp': '2025-01-01T00:00:02Z',
         'message': {'role': 'user', 'content': [{'text': 'Please submit.'}]}},
        {'type': 'compaction', 'timestamp': '2025-01-01T00:00:03Z'},
        {'type': 'message', 'timestamp': '2025-01-01T00:00:04Z',
         'message': {'role': 'user', 'content': [{'text': '{"round_index": 1}'}]}},
    ]
    (session / 'session.jsonl').write_text(''.join(json.dumps(entry) + '\n' for entry in entries))
    nodes = [{'node_id': f'main{i}', 'kind': 'main', 'round': i, 'session_dir': str(tmp_path)} for i in range(2)]
    result = session_timing(nodes, [])
    assert result['main0']['compactions'] == 1
    assert result['main1']['compactions'] == 0


def test_zero_measured_improvement_is_reported_from_receipt(tmp_path):
    group = tmp_path / 'groups/flow/snapshot/group'
    group.mkdir(parents=True)
    (group / 'close.json').write_text(json.dumps({
        'snapshot_id': 'snapshot', 'group_id': 'group', 'status': 'complete',
        'C_t': ['x'], 'X_t': ['x'], 'Y_t': {'x': 2.0},
        'selector_config': {'k': 1},
    }))
    rewards = tmp_path / 'rewards/flow.jsonl'
    rewards.parent.mkdir()
    rewards.write_text(json.dumps({
        'snapshot_id': 'snapshot', 'group_id': 'group', 'type': 'measured_attribution',
        'status': 'ok', 'value': 0.0, 'incumbent': 3.0,
    }) + '\n')
    close = summarize(tmp_path)['group_closes'][0]
    assert close['total_improvement'] == 0.0
    assert close['conservation_difference'] == 0.0


def test_report_reads_configured_snapshot_index(tmp_path):
    from types import SimpleNamespace

    index = SimpleNamespace(query=lambda table: [{"snapshot_id": "dev_d085/flow/r1", "gp_available": True},
                                                {"snapshot_id": "other/run/r1", "gp_available": True}])
    assert summarize(tmp_path, index=index)["snapshots"] == [{"snapshot_id": "dev_d085/flow/r1", "gp_available": True}]


def test_report_includes_queue_and_throttle_threshold(tmp_path):
    report = summarize(tmp_path, throttle_ratio=0.2)
    assert report['queue_wait_sec'] == 0
    assert report['throttle_ratio'] == 0.2
    assert 'Episode queue wait seconds: 0; throttle ratio (current deployment): 0.2' in markdown(report)


def test_report_counts_retried_gateway_attempts(tmp_path):
    episode = tmp_path / 'episodes/flow/dev_d085/flow/r1/group/p0-a0'
    proxy = episode / 'raw/proxy'
    proxy.mkdir(parents=True)
    (episode / 'record.json').write_text(json.dumps({
        'episode_id': episode.relative_to(tmp_path).as_posix(),
        'calls': (episode / 'calls.jsonl').relative_to(tmp_path).as_posix(),
        'status': 'ok', 'failure': None, 'admission': [],
        'usage': {'truncated': 0, 'queue_wait_sec': 3.0},
    }))
    (episode / 'calls.jsonl').write_text('')
    (proxy / 'index.jsonl').write_text('{"status":200}\n')
    (proxy / 'attempts.jsonl').write_text('{"status":429,"error":null}\n{"status":200,"error":null}\n')
    report = summarize(tmp_path, throttle_ratio=0.2)
    assert report['episode_provider_attempts']['count'] == 2
    assert report['episode_provider_attempts']['logical_calls'] == 1
    assert report['episode_provider_attempts']['http_statuses'] == {'429': 1, '200': 1}
    assert report['queue_wait_sec'] == 3.0


def test_report_reads_legacy_snapshot_export_without_creating_database(tmp_path):
    snapshot_index = tmp_path / 'snapshots/index.jsonl'
    snapshot_index.parent.mkdir(parents=True)
    snapshot_index.write_text('{"snapshot_id":"dev_d085/flow/r1","gp_available":true}\n')
    report = summarize(tmp_path)
    assert len(report['snapshots']) == 1
    assert not (tmp_path / 'index/ldmrl.sqlite').exists()


def test_flow_report_filters_closures_and_rewards_by_target_group(tmp_path):
    snapshot_id = 'dev_d085/flow/r1'
    snap_index = tmp_path / 'snapshots/index.jsonl'
    snap_index.parent.mkdir(parents=True)
    snap_index.write_text(json.dumps({'snapshot_id': snapshot_id, 'gp_available': True}) + '\n')

    # Only g1 has closure and all 3 reward types; g0 has none.
    g1 = tmp_path / 'groups/flow' / snapshot_id / 'g1'
    g1.mkdir(parents=True)
    (g1 / 'close.json').write_text(json.dumps({
        'snapshot_id': snapshot_id, 'group_id': 'g1', 'status': 'complete',
        'C_t': ['x'], 'X_t': ['x'], 'Y_t': {'x': 2.0}, 'selector_config': {'k': 1},
    }))
    rewards = tmp_path / 'rewards/flow.jsonl'
    rewards.parent.mkdir(parents=True)
    rows = [
        {'snapshot_id': snapshot_id, 'group_id': 'g1', 'type': kind,
         'status': 'ok', 'value': 1.0, 'incumbent': 1.0}
        for kind in ('qei_single', 'qei_marginal', 'measured_attribution')
    ]
    rewards.write_text(''.join(json.dumps(r) + '\n' for r in rows))

    g0_report = summarize(tmp_path, group_id='g0')
    g0_checks = batch2_checks(g0_report)
    assert g0_report['group_closes'] == []
    assert g0_report['reward_groups'] == []
    assert g0_checks['all_groups_closed'] is False
    assert g0_checks['three_reward_types_per_group'] is False

    g1_report = summarize(tmp_path, group_id='g1')
    g1_checks = batch2_checks(g1_report)
    assert len(g1_report['group_closes']) == 1
    assert g1_checks['all_groups_closed'] is True
    assert g1_checks['three_reward_types_per_group'] is True


def test_watch_stops_matching_campaign_with_same_commit(tmp_path):
    branch = tmp_path / 'campaigns/dev_d085/flow/harness/branches/round_0001'
    branch.mkdir(parents=True)
    (branch / 'leaves.json').write_text(json.dumps({'leaves': [
        {'status': 'ok', 'admission': []} for _ in range(4)
    ]}))
    shared_env = {
        **os.environ,
        'DATA_ROOT': str(tmp_path),
        'LDM_RL_COMMIT': 'same-commit-sha',
        'FLOW_WATCH_COMMIT': 'same-commit-sha',
    }
    process = subprocess.Popen([sys.executable, '-'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               text=True, env=shared_env)
    try:
        process.stdin.write('import time\nprint("ready", flush=True)\ntime.sleep(60)\n')
        process.stdin.close()
        assert process.stdout.readline().strip() == 'ready'
        script = Path(__file__).resolve().parents[1] / 'scripts/run_flow.sh'
        result = subprocess.run(['bash', str(script), 'watch'], env=shared_env,
                                capture_output=True, text=True, timeout=10, check=False)
        assert result.returncode == 1
        assert 'SYSTEMIC_PROBLEM round_0001 infra=0 pool=0 matched_campaign_processes=1' in result.stdout
        assert process.wait(timeout=5) == -signal.SIGTERM
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)
