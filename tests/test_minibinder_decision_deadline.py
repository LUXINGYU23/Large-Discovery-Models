import time
from types import SimpleNamespace
import pytest
from tasks.minibinder.bo.policies import portfolio as p


@pytest.mark.parametrize('channel', [0, 1, 2])
def test_baseline_published_before_rollout_timeout(monkeypatch, channel):
    support = ['s'+str(i) for i in range(32)]
    actions = {'ucb': list(range(32))}
    monkeypatch.setattr(p, 'prepare', lambda *a: ({}, support, actions, {'ucb': {}}, {'prepare_s': .01}))
    def timeout(*a): raise TimeoutError('rollout test')
    monkeypatch.setattr(p, 'compare', timeout)
    saved = []
    with pytest.raises(TimeoutError):
        p.decide(None, None, [], {}, 1, channel, SimpleNamespace(batch_oracle_count=100,
                 batch_gain_threshold_hits=.1), 42, publish=saved.append)
    assert len(saved) == 1
    baseline = saved[0]
    assert baseline['time_protection'] and baseline['mean_gain_hits'] is None
    assert baseline['selected_sequences'] == ([] if channel == 0 else support)
    assert baseline['accepted'] is False


def test_preparation_timeout_has_no_fabricated_baseline(monkeypatch):
    def timeout(*a): raise TimeoutError('encoding')
    monkeypatch.setattr(p, 'prepare', timeout)
    saved=[]
    with pytest.raises(TimeoutError):
        p.decide(None,None,[],{},1,0,SimpleNamespace(),42,publish=saved.append)
    assert saved == []


def test_bounded_timeout_returns_already_prepared_baseline(monkeypatch):
    baseline=dict(selected_sequences=['valid'],accepted=False,mean_gain_hits=None,
                  time_protection=True,decision='time_protection_legacy_policy')
    messages=[('stage',{'stage':'rollout'}),('baseline',baseline)]
    class Pipe:
        def poll(self,seconds):return bool(messages)
        def recv(self):return messages.pop(0)
        def close(self):pass
    class Process:
        def start(self):pass
        def join(self,timeout=None):pass
        def is_alive(self):return False
    monkeypatch.setattr(p.mp,'get_context',lambda mode:SimpleNamespace(
        Pipe=lambda **kw:(Pipe(),Pipe()),Process=lambda **kw:Process()))
    args=SimpleNamespace(bo_search_lengths=list(range(40,101)),bo_mf_quadrature=32,
                         batch_oracle_count=100,batch_gain_threshold_hits=.1)
    record=p.bounded_decide(None,None,[],{},1,1,args,42,deadline_seconds=.1)
    assert record['selected_sequences']==['valid']
    assert record['mean_gain_hits'] is None and record['timeout_stage']['stage']=='rollout'


def test_online_preparation_timeout_does_not_start_unbounded_fallback(tmp_path,monkeypatch):
    from tasks.minibinder.bo.runtime import batch as online
    from tasks.minibinder.ldm_task.procedure import parse_args
    from tasks.minibinder.core.schedule import Schedule,FAST,AFFINITY
    from test_minibinder_online_batch import Hub,sequence
    args=parse_args(['--method','sequence_bo','--backend','mock','--compute-acquisition','mfkg',
        '--compute-stop-rule','remaining_rounds_batch','--rollout-utility','purified_hit_fraction',
        '--batch-gain-threshold-hits','.1','--bo-compute-list-policy','rollout_portfolio',
        '--bo-final-policy','hit_probability'])
    args.out_dir=tmp_path
    model=SimpleNamespace(correlations=lambda:[],covariance_diagnostics=lambda:{})
    monkeypatch.setattr(online,'fit_posterior',lambda *a:SimpleNamespace(model=model))
    def timeout(*a,**k):raise TimeoutError('before baseline')
    def forbidden(*a,**k):raise AssertionError('no work outside deadline')
    monkeypatch.setattr(p,'bounded_decide',timeout)
    monkeypatch.setattr(online.light,'representatives',forbidden)
    hub=Hub(crash=False)
    with pytest.raises(TimeoutError,match='before baseline'):
        online.run(args,Schedule(((FAST,32),)*3+((AFFINITY,32),)*3),
                   [SimpleNamespace(sequence=sequence(i),round=1) for i in range(64)],hub)
    assert not hub.jobs
