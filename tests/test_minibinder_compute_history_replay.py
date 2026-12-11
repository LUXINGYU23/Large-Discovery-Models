from tasks.minibinder.repro.diagnostics.compute_history_replay import select_history, stop_summary, fingerprint
from tasks.minibinder.ldm_task.procedure import parse_args
import pytest


def fixture():
    initial=dict(sequences=['A'*40],history=[])
    source=dict(sequences=['A'*40,'C'*40,'D'*40,'E'*40],history=[
        [0,0,.1,None,None],[1,0,.2,None,None],[2,1,1,None,None],[3,2,7.4,None,None]])
    return initial,source


def test_prefix_only_exposes_observed_sequences_and_keeps_wet_fixed():
    initial,source=fixture()
    a,ha,ia=select_history(initial,source,0,1,1)
    b,hb,ib=select_history(initial,source,1,1,1)
    assert 'C'*40 not in a and 'C'*40 not in b
    assert fingerprint([r for r in ia if r[1]!=0])==fingerprint([r for r in ib if r[1]!=0])
    assert sum(r[1]==0 for r in ha)==0 and sum(r[1]==0 for r in hb)==1
    c,hc,ic=select_history(initial,source,2,1,1)
    assert 'C'*40 in c and [r[2] for r in hc if r[1]==0]==[.1,.2]


def test_unrevealed_scores_cannot_change_prefix():
    initial,source=fixture();before=select_history(initial,source,1,1,1)
    source['history'][1][2]=999
    assert select_history(initial,source,1,1,1)==before
    with pytest.raises(ValueError):select_history(initial,source,3,1,1)


def test_stopping_summary_distinguishes_rebound_and_uncertainty():
    def row(n,m,upper):return dict(c_count=n,replicates=[dict(mean_gain_hits=m,interval95_hits=[m-1,upper])]*2)
    rows=[row(0,1,2),row(32,-1,.2),row(64,1,2),row(96,-.1,.2),row(128,-.1,.2)]
    s=stop_summary(rows)
    assert s['first_both_replicates_stop']==32
    assert s['persistent_observed_tail_stop']==96
    assert s['persistent_upper_bound_stop'] is None and not s['global_convergence_proven']
    assert stop_summary(rows[:4])['persistent_observed_tail_stop'] is None


def test_entry_requires_two_snapshots_and_no_hub():
    base=['--method','sequence_bo','--backend','mock','--bo-diagnostic','compute_replay',
          '--rollout-utility','purified_hit_fraction','--rollout-snapshot','initial.json',
          '--rollout-snapshot','history.json']
    assert parse_args(base).replay_replicates==2
    assert parse_args(base+['--replay-compute-counts','0','--replay-compute-counts','32']).replay_compute_counts==[0,32]
    with pytest.raises(SystemExit):parse_args(base+['--hub-url','http://example.invalid'])
