import json

import pytest

from ldm_rl.tools.flow_report import distribution, markdown, session_timing, summarize, usage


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
        {'type': 'message', 'timestamp': '2025-01-01T00:00:02Z', 'message': {'role': 'user'}},
        {'type': 'message', 'timestamp': '2025-01-01T00:00:05Z',
         'message': {'role': 'assistant', 'timestamp': 1735689603000, 'content': [{'type': 'toolCall'}]}},
        {'type': 'message', 'timestamp': '2025-01-01T00:00:07Z', 'message': {'role': 'toolResult'}},
    ]
    (session / 'session.jsonl').write_text(''.join(json.dumps(entry) + '\n' for entry in entries))
    nodes = [{'node_id': 'leaf', 'kind': 'leaf', 'session_dir': str(tmp_path)}]
    assert session_timing(nodes, [{'node_id': 'leaf'}])['leaf'] == {
        'generation_including_wait_sec': 2.0, 'tool_elapsed_sec': 2.0, 'calls': 1,
    }


def test_post_diff_comparison_marks_incomplete_runs(tmp_path):
    report = summarize(tmp_path)
    rendered = markdown(report, report)
    assert 'post-diff, dev black-box' in rendered
    assert 'Completed exported rounds: 0 / None' in rendered
    assert 'campaign_calls_per_round": null' in rendered
    assert 'pre-diff limitation' not in rendered
