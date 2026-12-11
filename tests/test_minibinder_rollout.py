import json
import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import norm

from tasks.minibinder.bo.modeling.conditioning import GaussianState, report_moments
from tasks.minibinder.bo.policies.rollout import RolloutProblem, select_batch, trajectory


@pytest.mark.parametrize('kind,value,lo,hi', [('binary',0,-np.inf,np.inf),('binary',1,-np.inf,np.inf),
    ('interval',None,-np.inf,.2),('interval',None,.5,np.inf),('interval',None,-.3,.7)])
def test_moments_match_direct_numerical_integration(kind,value,lo,hi):
    mu,var=.3,.7
    state=GaussianState([mu],[[var]])
    state.condition(0,kind,value,lo,hi)
    def weight(x):
        probability=ndtr((2*value-1)*x) if kind=='binary' else ndtr((hi-x)/.2)-ndtr((lo-x)/.2)
        return norm.pdf(x,mu,math.sqrt(var))*probability
    z=quad(weight,-9,9,epsabs=1e-11)[0]
    mean=quad(lambda x:x*weight(x),-9,9,epsabs=1e-11)[0]/z
    variance=quad(lambda x:(x-mean)**2*weight(x),-9,9,epsabs=1e-11)[0]/z
    assert state.mean[0]==pytest.approx(mean,abs=1e-8)
    assert state.variance[0]==pytest.approx(variance,abs=1e-8)


def test_gaussian_update_and_psd():
    cov=np.array([[1,.6],[.6,2.]])
    state=GaussianState([0,1],cov)
    state.condition(0,value=2)
    expected=cov-np.outer(cov[:,0],cov[:,0])/1.04
    assert np.allclose(state.mean,[2/1.04,1+1.2/1.04])
    assert np.allclose(np.column_stack([state.column(i) for i in range(2)]),expected)
    for n in range(20):state.condition(n%2,'binary',value=n%2)
    assert np.linalg.eigvalsh(np.column_stack([state.column(i) for i in range(2)])).min()>0


def problem(round=1,rho=0):
    n=12
    k=.3+np.eye(n)*.7
    cov=np.block([[k,.2*k,np.zeros((n,1))],[.2*k,k,rho*k[:,:1]],
                  [np.zeros((1,n)),rho*k[:1],np.ones((1,1))]])
    return RolloutProblem(np.r_[np.zeros(n),np.linspace(6,7,n),.5],cov,n,1,round,quota=2,group=1)


def test_independent_compute_has_exactly_zero_gain_and_no_list_changes():
    result=problem().evaluate(8,42)
    assert all(r['gain']==0 and r['paired_se']==0 and r['mean_list_replacements']==0 for r in result)


def test_one_remaining_round_matches_short_horizon_and_reproducible():
    p=problem(6,.6)
    a=p.evaluate(32,17)
    assert a[0]['paired_differences']==a[1]['paired_differences']
    assert a[0]['paired_differences']==p.evaluate(32,17)[0]['paired_differences']


def test_terminal_gain_matches_two_alternative_analytic_value():
    # One final recommendation: the rollout utility expectation equals analytic KG.
    cov=np.eye(5);cov[2,4]=cov[4,2]=.8
    p=RolloutProblem(np.array([0.,0.,0.,.2,0.]),cov,2,1,6,quota=1,group=1)
    row=p.evaluate(3000,19,horizons=('next_batch',))[0]
    sd=.8/math.sqrt(1.04);z=.2/sd
    expected=sd*norm.pdf(z)-.2*ndtr(-z)
    assert row['gain']==pytest.approx(expected,abs=3*row['paired_se'])


def test_policy_cannot_see_truth_and_deduplicates_per_assay():
    p=problem();a=trajectory(GaussianState(p.mean,p.covariance),np.zeros(25),np.zeros((6,12)),12,1,quota=2)
    b=trajectory(GaussianState(p.mean,p.covariance),np.ones(25)*9,np.zeros((6,12)),12,1,quota=2)
    assert a['lists'][0]==b['lists'][0]
    assert len(set(sum(a['lists'][:3],[])))==6
    assert len(set(sum(a['lists'][3:],[])))==6


def test_selection_matches_existing_wet_acquisition():
    import torch
    from tasks.minibinder.bo.search.acquisition import WetAcquisition
    p=problem();n=p.size
    class Info:
        model=None
        def joint(self,x):
            i=(x[...,-1].long()-1)*n+x[...,0].long()
            m=torch.as_tensor(p.mean,dtype=torch.float64)[i]
            c=torch.as_tensor(p.covariance,dtype=torch.float64)[i.unsqueeze(-1),i.unsqueeze(-2)]
            return m,c
    for channel in (1,2):
        chosen=[];pending=[]
        x=torch.arange(n,dtype=torch.float64)[:,None,None]
        for _ in range(3):
            acq=WetAcquisition(Info(),channel,pending=pending)
            scores=acq(x);scores[chosen]=-torch.inf
            j=int(scores.argmax());chosen.append(j)
            v=torch.tensor([j],dtype=torch.float64);pending.append((v,acq.fantasy_noise(v)))
        assert chosen==select_batch(GaussianState(p.mean,p.covariance),n,channel,3,group=1)


def test_offline_parser_forbids_hub_and_uses_unified_entry(tmp_path):
    from tasks.minibinder.ldm_task.procedure import parse_args
    base=['--method','sequence_bo','--backend','prodigy','--bo-diagnostic','rollout','--rollout-snapshot',str(tmp_path/'s.json')]
    args=parse_args(base)
    assert args.bo_diagnostic=='rollout' and args.rollout_sizes==[256,512,1024]
    with pytest.raises(SystemExit):parse_args(base+['--hub-url','http://localhost:1'])
    args=parse_args(base+['--rollout-sizes','256','--rollout-sizes','512',
                         '--rollout-paths','8','--rollout-paths','32','--rollout-paths','128'])
    assert args.rollout_sizes==[256,512] and args.rollout_paths==[8,32,128]


def test_offline_entry_never_constructs_feedback(tmp_path,monkeypatch):
    from tasks.minibinder.ldm_task.procedure import main
    from tasks.minibinder.repro.diagnostics import rollout_diagnostic
    from tasks.minibinder.bo.runtime import feedback as bo_feedback
    def forbidden(*a,**kw):raise AssertionError('offline entry tried to create a Hub provider')
    monkeypatch.setattr(bo_feedback,'StructureFeedback',forbidden)
    called=[]
    monkeypatch.setattr(rollout_diagnostic,'run_diagnostic',lambda args:called.append(args.bo_diagnostic) or 0)
    assert main(['--method','sequence_bo','--backend','prodigy','--bo-diagnostic','rollout',
                 '--rollout-snapshot',str(tmp_path/'s.json')])==0
    assert called==['rollout']


def test_snapshot_allowlist_ignores_private_additions(tmp_path):
    from tasks.minibinder.repro.diagnostics.rollout_diagnostic import public_snapshot
    f=tmp_path/'public.json'
    data=dict(target_value_scale='absolute_pKd',sequences=['A'*40],history=[],round=1,hidden_prodigy='DO NOT USE')
    f.write_text(json.dumps(data));a=public_snapshot(f)
    assert 'hidden_prodigy' not in a
    assert a['history']==[]
