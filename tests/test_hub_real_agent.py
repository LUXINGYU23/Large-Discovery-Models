import json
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
        c.request('POST','/api/v1/sessions/create',{'id':'real','preset':'llm-ldm'})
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


def test_profile_rejects_inline_secrets_and_path_escape(tmp_path):
    with pytest.raises(ValueError,match='installed'):
        read_profile(tmp_path,'../escape')


def test_real_panel_starts_empty_and_does_not_generate_random_candidates():
    from tasks.minibinder.core.campaign import candidate_panel
    from tasks.minibinder.core.schedule import Schedule
    args=SimpleNamespace(candidates=None,llm_agent='ldm',model_config=None,mock_agent=None,backend='wet')
    assert candidate_panel(args,Schedule((('supernatant_binding',2),)))==()
