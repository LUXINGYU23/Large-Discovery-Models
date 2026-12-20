import pytest

from tasks.minibinder.research.benchmark_context import (
    resolve_benchmark_context, with_benchmark_context, benchmark_instructions,
)


def test_exact_model_opt_in_and_public_only():
    profile = {'model': 'model-a'}
    assert resolve_benchmark_context(profile, backend='prodigy') is None
    profile['research_benchmark_context'] = {'models': ['model-b']}
    assert resolve_benchmark_context(profile, backend='prodigy') is None
    profile['research_benchmark_context']['models'].append('model-a')
    value = resolve_benchmark_context(profile, backend='prodigy')
    assert 'not physical' in value['assay_feedback']
    assert 'unchanged' not in value  # no free-form replacement for target/task
    assert 'safeguards' in value['behavior']
    assert not any(x in str(value).lower() for x in ['prodigy', '0.6', 'binding_probability'])
    payload = with_benchmark_context({'task': {'target': 'IL7RA'}}, value)
    payload['benchmark_context']['scope'] = 'modified'
    assert value['scope'] != 'modified'
    assert payload['task']['target'] == 'IL7RA'
    assert with_benchmark_context({'history': []}, None) == {'history': []}
    assert benchmark_instructions(None) == ''


@pytest.mark.parametrize('config', [True, {'models': '*'}, {'models': ['model-*']},
    {'models': [None]}, {'models': ['']}, {'models': ['a'], 'prompt': 'replacement'}])
def test_invalid_config(config):
    with pytest.raises(ValueError, match='exact model-name'):
        resolve_benchmark_context({'model': 'a', 'research_benchmark_context': config}, backend='prodigy')


def test_never_claim_real_assays_are_simulated():
    with pytest.raises(ValueError, match='wet/CRO'):
        resolve_benchmark_context({'model': 'a', 'research_benchmark_context': {'models': ['a']}}, backend='wet')


def test_pure_prompt_and_repair_keep_the_same_factual_context(tmp_path):
    import json
    from dataclasses import dataclass
    from types import SimpleNamespace
    from tasks.minibinder.core.real_agent import RealAgentPanel
    from tasks.minibinder.core.schedule import Schedule, FAST
    from ldm_tts.harness import HarnessSubmissionError

    panel = RealAgentPanel.__new__(RealAgentPanel)
    panel.profile = dict(model='carbon', task_description='fixed task', max_provider_calls=100,
                         research_benchmark_context={'models': ['carbon']})
    panel.benchmark_context = resolve_benchmark_context(panel.profile, backend='prodigy')
    panel.directory = tmp_path
    panel.root = tmp_path/'research'
    panel.args = SimpleNamespace(llm_agent='pure', compute_screen_budget=None)
    panel.compute_search = None
    panel.optional_public_compute = True
    panel.allow_assay_repeats = False
    panel.hit_objective = {'hit_kd_nm': 10}
    panel.tools = SimpleNamespace(target='fixed-target', schedule=Schedule(((FAST, 1),)),
        catalog=lambda _: [], training_scores=lambda _: {}, allow_backups=False)
    panel.check = lambda: None
    panel.history = lambda: []
    panel.budget = SimpleNamespace(finish_research=lambda: None)
    panel.freeze_proposals = lambda number, ids: ids
    messages = []

    @dataclass
    class Result:
        profile_id: str
        submission_status: str
        validation_errors: tuple
        submission: dict

    class Client:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def run_turn(self, turns, **kwargs):
            messages.append(json.loads(turns[0].message))
            repaired = len(messages) == 2
            return (Result('researcher', 'accepted' if repaired else 'rejected',
                () if repaired else (HarnessSubmissionError('/candidate_ids', 'missing', 'Missing ID', 'Supply ID'),),
                {'candidate_ids': ['valid-candidate']} if repaired else {}),)

    panel.client = lambda *args, **kwargs: Client()
    panel.authorize = lambda _: True
    assert panel.research(1) == ['valid-candidate']
    assert len(messages) == 2
    assert 'repair' in messages[1]
    for message in messages:
        assert message['benchmark_context'] == panel.benchmark_context
        assert message['target'] == 'fixed-target'
        assert 'prodigy' not in json.dumps(message['benchmark_context']).lower()
    frozen = json.loads((tmp_path/'round-1-agent-context.json').read_text())
    assert frozen['benchmark_context'] == panel.benchmark_context
    assert 'simulated oracle assay receipts' in (panel.root/'direct/agent.md').read_text()
    panel.make_profiles(tmp_path/'alternative', ('alternative',))
    assert 'simulated oracle assay receipts' in (tmp_path/'alternative/agent.md').read_text()


@pytest.mark.parametrize('legacy', [False, True])
def test_pure_cannot_change_disclosure_on_resume(tmp_path, legacy):
    import json
    from types import SimpleNamespace
    from tasks.minibinder.core.real_agent import RealAgentPanel
    profile = tmp_path/'profile.json'
    profile.write_text(json.dumps({'model': 'carbon', 'research_benchmark_context': {'models': ['carbon']}}))
    if legacy:
        (tmp_path/'round-1-agent-context.json').write_text('{}')
    else:
        (tmp_path/'benchmark-context.json').write_text(json.dumps({'model': 'carbon', 'context': None}))
    with pytest.raises(ValueError, match='new session'):
        RealAgentPanel(SimpleNamespace(agent_profile=profile, backend='prodigy'), None, tmp_path, None)
