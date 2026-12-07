"""A shared calculation queue can outlive the old fifteen-second demo deadline."""
from types import SimpleNamespace
import pytest
from tasks.minibinder.repro.synthetic_mf.agent import MockAgentPanel
import tasks.minibinder.repro.synthetic_mf.agent as module


@pytest.mark.parametrize('timeout,should_timeout', [(300, False), (10, True)])
def test_queue_wait_keeps_stable_job_and_freezes_only_after_return(tmp_path, monkeypatch, timeout, should_timeout):
    row = {'candidate_id':'c1','sequence':'A'*40,'round':1}
    frozen = {'candidates':[row],'scores':{'A'*40:0.2}}
    tools = SimpleNamespace(register=lambda _:None, frozen=lambda _:None,
                            catalog=lambda _:[row], freeze=lambda _:frozen)
    states = iter(['pending','completed'])
    def client(name, args):
        if name == 'register_candidates':return {}
        status = next(states) if name == 'simulation_status' else 'pending'
        return {'jobs':[{'job_id':'stable-job','candidate_id':'c1','status':status}]}
    ticks = iter([0,16,32])
    monkeypatch.setattr(module.time,'monotonic',lambda:next(ticks))
    monkeypatch.setattr(module.time,'sleep',lambda _:None)
    monkeypatch.setattr(module,'random_families',lambda *a,**k:[SimpleNamespace(sequence='A'*40)])
    agent = MockAgentPanel([],tools,tmp_path,42,'ldm',None,client,timeout)
    agent.history = lambda:[]
    if should_timeout:
        with pytest.raises(TimeoutError,match='resume to reuse'):
            agent.prepare(1)
    else:
        assert agent.prepare(1) == frozen
