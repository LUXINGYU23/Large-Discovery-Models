import json
import threading
import time
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
import pytest
from tasks.minibinder.core.real_agent import CallBudget
from ldm_tts.hub.profiles import read_profile
from test_hub import hub, register


def test_provider_budget_durable_and_conflicts(tmp_path):
    path=tmp_path/'budget.json'
    def request(n,d='a'):
        return SimpleNamespace(profile_id='researcher',turn_id='r1',provider_request_id=str(n),request_digest=d)
    budget=CallBudget(path,2,60)
    assert budget.authorize(request(1))
    restored=CallBudget(path,2,60)
    assert restored.authorize(request(1))
    assert not restored.authorize(request(1,'different'))
    assert restored.authorize(request(2))
    assert not restored.authorize(request(3))
    restored.state['started_at']=0
    assert not restored.authorize(request(4))


def test_no_real_start_without_profile_or_routes(hub):
    _,c,_=hub
    with pytest.raises(ValueError,match='profile'):
        c.request('POST','/api/v1/sessions/create',{'id':'real','preset':'llm-pure'})
    assert not c.request('GET','/api/v1/sessions')['items']


def test_stage_budget_reserves_later_round(tmp_path):
    b=CallBudget(tmp_path/'budget.json',8,60,rounds=2,per_turn=2)
    def request(role,round,n):
        return SimpleNamespace(profile_id=role,turn_id=f'{role}_round_{round:04d}',provider_request_id=str(n),request_digest='a')
    assert b.authorize(request('a',1,1)) and b.authorize(request('a',1,2))
    assert not b.authorize(request('a',1,3))
    assert b.authorize(request('b',1,1)) and b.authorize(request('b',1,2))
    assert not b.authorize(request('c',1,1))
    assert b.authorize(request('a',2,1))


def test_screened_agent_wall_time_excludes_waiting(tmp_path, monkeypatch):
    import tasks.minibinder.core.real_agent as real_agent

    now = [100.0]
    monkeypatch.setattr(real_agent.time, "time", lambda: now[0])
    path = tmp_path / "active-budget.json"
    b = CallBudget(path, 8, 10, active_only=True)
    b.start_research()
    now[0] += 6
    b.finish_research()
    now[0] += 80000
    restarted = CallBudget(path, 8, 10, active_only=True)
    assert not restarted.expired
    restarted.start_research()
    now[0] += 5
    assert restarted.expired


def test_explicit_turn_override_preserves_history_and_other_limits(tmp_path):
    path = tmp_path / 'llm-budget.json'
    def req(turn, n):
        return SimpleNamespace(profile_id='researcher', turn_id=turn,
                               provider_request_id=str(n), request_digest='a')
    budget = CallBudget(path, 5, 60, per_turn=1)
    assert budget.authorize(req('r1', 1))
    assert not budget.authorize(req('r1', 2))
    path.with_name('llm-budget-overrides.json').write_text(json.dumps(
        {'per_turn': {'researcher:r1': 4}, 'reason': 'authorized submission recovery'}))
    resumed = CallBudget(path, 5, 60, per_turn=1)
    assert resumed.authorize(req('r1', 1))
    assert len(resumed.state['calls']) == 1
    assert resumed.authorize(req('r1', 2))
    assert resumed.authorize(req('r2', 1))
    assert not resumed.authorize(req('r2', 2))
    assert resumed.authorize(req('r1', 3))
    assert resumed.authorize(req('r1', 4))
    assert not resumed.authorize(req('r3', 1))
    path.with_name('llm-budget-overrides.json').write_text('{"per_turn":{"researcher:r1":6}}')
    with pytest.raises(ValueError, match='budget override'):
        CallBudget(path, 5, 60, per_turn=1)


def test_profile_rejects_inline_secrets_and_path_escape(tmp_path):
    with pytest.raises(ValueError,match='installed'):
        read_profile(tmp_path,'../escape')


def test_real_panel_starts_empty_and_does_not_generate_random_candidates():
    from tasks.minibinder.core.campaign import candidate_panel
    from tasks.minibinder.core.schedule import Schedule
    args=SimpleNamespace(candidates=None,llm_agent='ldm',model_config=None,mock_agent=None,backend='wet')
    assert candidate_panel(args,Schedule((('supernatant_binding',2),)))==()


def test_pure_repeat_survives_validation_freeze_and_hub_dispatch(hub):
    from ldm_tts.async_runtime import CampaignConfig, Controller
    from ldm_tts.async_runtime.es_client import ESClient
    from ldm_tts.harness import HarnessSubmissionRequest
    from ldm_tts.hub.client import SimulationTools
    from ldm_tts.hub.service import preset
    from tasks.minibinder.core.campaign import AssayRounds
    from tasks.minibinder.core.protocol import AssayCodec
    from tasks.minibinder.core.real_agent import RealAgentPanel, validate_shortlist
    from tasks.minibinder.core.schedule import AFFINITY, FAST, Schedule

    service, client, root = hub
    path = register(client, root, 'repeat-test')
    routes = preset('mock')
    service.apply_routes({**routes, 'mock_enabled': True})
    schedule = Schedule(((FAST, 1), (AFFINITY, 1), (AFFINITY, 2)))
    tools = SimulationTools(path / 'tools.json', client=client, session_id='repeat-test',
                            target='target-v1', schedule=schedule, allow_shortlist=True)
    repeat_sequence = 'ACDEFGHIKLMNPQRSTVWY' * 3
    unused_sequence = repeat_sequence[::-1]
    panel = RealAgentPanel.__new__(RealAgentPanel)
    panel.tools, panel.directory, panel.lock = tools, path, threading.RLock()
    panel.allow_assay_repeats = panel.optional_public_compute = True
    panel.compute_search = None
    panel.args = SimpleNamespace(llm_agent='pure', simulation_wait_seconds=10)
    panel.profile = {}
    panel.check = lambda: None

    def prepare(number):
        if (frozen := tools.frozen(number)) is not None:
            return frozen
        panel.number = number
        cid = f'c{number}'
        rows = [{'candidate_id': cid, 'round': number, 'sequence': repeat_sequence}]
        if number == 3:
            rows.append({'candidate_id': 'unused', 'round': number, 'sequence': unused_sequence})
        assert panel.dispatch('register_candidates', {'candidates': rows})['candidate_ids'] == [r['candidate_id'] for r in rows]
        catalog = {row['candidate_id']: row for row in tools.catalog(number)}
        chosen = [cid, cid] if number == 3 else [cid]

        def validate(attempt, ids=chosen):
            request = HarnessSubmissionRequest('researcher', f'r{number}', attempt, {'candidate_ids': ids})
            return validate_shortlist(request, catalog, len(chosen),
                                      previously_assayed=panel.previously_assayed(number), max_attempts=3)

        if number == 3:
            assert validate(1).decision == validate(2).decision == 'retry'
            assert validate(3, [cid, 'unregistered']).decision == 'retry'
            assert validate(3).receipt == 'Accepted as repeat assays: c3, c3'
            with pytest.raises(ValueError, match='shortlist'):
                tools.freeze(number, selected_ids=chosen)
        else:
            assert validate(1).decision == 'accept'
        return panel.freeze_proposals(number, chosen)

    panel.prepare = prepare
    with Controller(path / 'controller.sqlite3', CampaignConfig('repeat-test', budget=4, concurrency=2),
                    codec=AssayCodec(), client=ESClient(client.url, token=client.token),
                    proposer=panel, pacing=AssayRounds(schedule)) as controller:
        panel.history = controller.observations
        deadline = time.monotonic() + 20
        while not controller.finished and time.monotonic() < deadline:
            controller.step()
            time.sleep(.02)
        assert controller.finished, controller.view()
        observations = controller.observations()
    assert len(observations) == 4
    assert len({obs.canonical_key for obs in observations}) == 4
    assert len({request['experiment_id'] for request in service.requests(session_id='repeat-test')}) == 4
    assert {obs.candidate.payload.get('repeat_id') for obs in observations} == {
        None, 'round-3-slot-1', 'round-3-slot-2',
    }
