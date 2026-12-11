"""Pure numerical checks: no Hub or structure oracle."""
import itertools
import json

import numpy as np
import pytest

from tasks.minibinder.bo.modeling.conditioning import GaussianState
from tasks.minibinder.bo.policies.rollout import RolloutProblem, trajectory
from tasks.minibinder.ldm_task.procedure import parse_args
from tests.test_minibinder_rollout import problem


def fixed_trajectory(monkeypatch, lists, truth, start=1, quota=1, bounds=(5.5,8.5)):
    import tasks.minibinder.bo.policies.rollout as mod
    choices=iter(lists)
    monkeypatch.setattr(mod,'select_batch',lambda *a,**kw:next(choices))
    n=len(truth)
    return trajectory(GaussianState(np.r_[np.zeros(n),truth],np.eye(2*n)),np.r_[np.zeros(n),truth],
                      np.zeros((6,n)),n,start,quota=quota,bounds=bounds)


def test_only_purified_rounds_count_and_denom_is_fixed(monkeypatch):
    r=fixed_trajectory(monkeypatch,[[0],[0],[0],[1],[2],[3]],np.array([20.,7.,8.,6.]))
    assert r['remaining_rounds']==20  # historical legacy objective, intentionally unchanged
    assert r['purified_hits_by_round']=={'4':1,'5':1,'6':0}
    assert r['purified_hit_fraction']==pytest.approx(2/3)
    last=fixed_trajectory(monkeypatch,[[0]],np.array([7.]),start=6)
    assert last['purified_hit_fraction']==pytest.approx(1/3)
    full=fixed_trajectory(monkeypatch,[list(range(32))],np.full(32,7.),start=6,quota=32)
    assert full['purified_hit_fraction']==pytest.approx(32/96)


def test_many_hits_preferred_to_one_exceptional_hit(monkeypatch):
    a=fixed_trajectory(monkeypatch,[[0,1,2]],np.array([20.,6.,6.,7.1,7.1,7.1]),start=6,quota=3)
    b=fixed_trajectory(monkeypatch,[[3,4,5]],np.array([20.,6.,6.,7.1,7.1,7.1]),start=6,quota=3)
    assert a['remaining_rounds']>b['remaining_rounds']
    assert a['purified_hit_fraction']<b['purified_hit_fraction']


def test_exhaustive_small_terminal_counts_and_censoring(monkeypatch):
    expectation=0.
    for bits in itertools.product((0,1),repeat=3):
        truth=np.array([6.+b for b in bits])
        r=fixed_trajectory(monkeypatch,[[0],[1],[2]],truth,start=4,bounds=(5.5,6.5))
        assert r['purified_hit_fraction']==sum(bits)/3
        probability=np.prod([p if b else 1-p for p,b in zip((.2,.5,.8),bits)])
        expectation+=probability*r['purified_hit_fraction']
    assert expectation==pytest.approx((.2+.5+.8)/3)


def test_seen_q_excluded_b_can_be_reused_and_no_history_mutation():
    n=12;truth=np.r_[np.zeros(n),np.linspace(6,8,n)]
    state=GaussianState(truth,np.eye(2*n));seen={1:{11},2:{10}}
    r=trajectory(state,truth,np.zeros((6,n)),n,4,quota=2,seen=seen,final_policy='pessimistic_hit')
    chosen=sum(r['purified_lists'].values(),[])
    assert len(chosen)==len(set(chosen))==6 and 10 not in chosen and 11 in chosen
    assert seen=={1:{11},2:{10}}


def test_independent_zero_and_same_paths_reproduce_legacy():
    p=problem();p.utility='purified_hit_fraction'
    rows=p.evaluate(8,42,horizons=('remaining_rounds',),utilities=('best_pkd','purified_hit_fraction'))
    assert all(r['gain']==r['paired_se']==0 for r in rows)
    assert rows[1]['denominator']==6
    legacy=problem().evaluate(8,42,horizons=('remaining_rounds',))[0]
    assert rows[0]['paired_differences']==legacy['paired_differences']
    # Adding the same fixed historical hits to both arms cannot change their difference.
    a,b=rows[1]['direct_value'],rows[1]['compute_value']
    assert (b+2/6)-(a+2/6)==pytest.approx(b-a)


def test_same_lists_zero_even_with_correlated_compute(monkeypatch):
    import tasks.minibinder.bo.policies.rollout as mod
    monkeypatch.setattr(mod,'select_batch',lambda state,size,channel,quota,excluded=(),**kw:
                        [i for i in range(size) if i not in excluded][:quota])
    p=problem(rho=.5);p.utility='purified_hit_fraction'
    assert p.evaluate(16,42,horizons=('remaining_rounds',))[0]['gain']==0


def test_parser_requires_explicit_units_and_remaining_horizon():
    base=['--method','sequence_bo','--backend','mock','--compute-acquisition','mfkg',
          '--rollout-utility','purified_hit_fraction','--compute-stop-rule','remaining_rounds']
    with pytest.raises(SystemExit):parse_args(base)
    with pytest.raises(SystemExit):parse_args(base+['--rollout-cost-threshold','.001'])
    diag=['--method','sequence_bo','--backend','prodigy','--bo-diagnostic','rollout',
          '--rollout-snapshot','public.json','--rollout-utility','purified_hit_fraction']
    assert parse_args(diag).rollout_horizons==['remaining_rounds']
    with pytest.raises(SystemExit):parse_args(diag+['--rollout-horizons','next_batch'])
    with pytest.raises(SystemExit):parse_args(diag+['--hub-url','http://localhost'])
    p=problem();p.utility='purified_hit_fraction'
    with pytest.raises(ValueError,match='remaining_rounds'):p.evaluate(8,42)


def test_screen_selects_union_without_confirmation_reselection():
    from tasks.minibinder.repro.diagnostics.rollout_hit_diagnostic import screen_union
    rows=[dict(root=i,utility=u,gain=float(i if u=='best_pkd' else -i))
          for i in range(8) for u in ('best_pkd','purified_hit_fraction')]
    assert screen_union(rows)==[0,1,6,7]


def test_snapshot_private_fields_ignored(tmp_path):
    from tasks.minibinder.repro.diagnostics.rollout_diagnostic import public_snapshot
    path=tmp_path/'s.json'
    data=dict(round=1,target_value_scale='absolute_pKd',sequences=['A'*40],history=[],features={},hidden={'q':10})
    path.write_text(json.dumps(data));a=public_snapshot(path)
    data['hidden']={'q':-10};path.write_text(json.dumps(data));b=public_snapshot(path)
    for d in (a,b):d.pop('sha256')
    assert a==b


def test_new_offline_entry_never_creates_provider_or_network(tmp_path,monkeypatch):
    import socket
    from tasks.minibinder.ldm_task.procedure import main
    from tasks.minibinder.repro.diagnostics import rollout_hit_diagnostic
    from tasks.minibinder.bo.runtime import feedback as bo_feedback
    def forbidden(*a,**kw):raise AssertionError('offline must not evaluate')
    monkeypatch.setattr(bo_feedback,'StructureFeedback',forbidden)
    monkeypatch.setattr(socket.socket,'connect',forbidden)
    called=[]
    monkeypatch.setattr(rollout_hit_diagnostic,'run',lambda args:called.append(args.rollout_utility) or 0)
    assert main(['--method','sequence_bo','--backend','prodigy','--bo-diagnostic','rollout',
                 '--rollout-utility','purified_hit_fraction','--rollout-snapshot',str(tmp_path/'s.json')])==0
    assert called==['purified_hit_fraction']


def test_fraction_cost_threshold_uses_expected_hits_divided_by_96():
    from tasks.minibinder.repro.legacy.rollout_stop import cost_gate
    row={'gain':.1/96,'paired_se':0}
    assert cost_gate(row,1,.05/96)['decision']=='compute'
    assert cost_gate(row,1,.25/96)['decision']=='rollout_below_cost'
    assert cost_gate(row,2,.05/96)['decision']=='rollout_below_cost'


def test_changed_private_data_cannot_change_computed_diagnostic(tmp_path):
    from tasks.minibinder.repro.diagnostics.rollout_diagnostic import public_snapshot
    def evaluate(path):
        data=public_snapshot(path);n=len(data['sequences'])
        # A deterministic prior independent of any withheld fields.
        p=RolloutProblem(np.r_[np.zeros(n),np.full(n,6.8),.5],np.eye(2*n+1),n,1,
                         start_round=data['round'],quota=1,utility='purified_hit_fraction')
        return p.evaluate(16,42,horizons=('remaining_rounds',))[0]['paired_differences']
    path=tmp_path/'s.json'
    data=dict(round=4,target_value_scale='absolute_pKd',sequences=['A'*40,'C'*40,'D'*40],history=[],hidden_prodigy=[1,2,3])
    path.write_text(json.dumps(data));a=evaluate(path)
    data['hidden_prodigy']=[1e-15,1e10,-100];path.write_text(json.dumps(data))
    assert a==evaluate(path)
