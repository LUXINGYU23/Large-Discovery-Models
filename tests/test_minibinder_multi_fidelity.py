import math

import gpytorch
import pytest
import torch

from tasks.minibinder.bo.policies.multi_fidelity import MultiFidelityValue, cost_decision, outcome_nodes
from tasks.minibinder.bo.policies.multi_fidelity import resolve_uncertain, refine_comparison, paired_estimate
from tasks.minibinder.repro.synthetic_mf.numeric_information import Information
from tasks.minibinder.bo.modeling.gp import COMPUTE, TARGET, DTYPE

torch.set_num_threads(1)


class ToyGP(torch.nn.Module):
    def __init__(self,rho=.5,mean=6.):
        super().__init__()
        self.rho,self.mean=rho,mean

    def forward(self,X):
        loc,task=X[...,0],X[...,1].long()
        k=torch.exp(-100*(loc.unsqueeze(-1)-loc.unsqueeze(-2)).square())
        b=torch.eye(3,dtype=DTYPE)
        b[0,2]=b[2,0]=self.rho
        cov=k*b[task.unsqueeze(-1),task.unsqueeze(-2)] + 1e-9*torch.eye(len(X[0]) if X.ndim==3 else len(X),dtype=DTYPE)
        return gpytorch.distributions.MultivariateNormal(torch.full_like(loc,self.mean),cov)


def acq(strategy='mfkg',channel=COMPUTE,rho=.5,**kw):
    posterior=Information(ToyGP(rho),"local",42,vector_inputs=True)
    return MultiFidelityValue(posterior,strategy,channel,torch.tensor([[0.],[1.]],dtype=DTYPE),
                              integration=128,samples=2048,**kw)


def test_kg_two_independent_recommendations_matches_analytic():
    value=acq()(torch.tensor([[[0.]]],dtype=DTYPE)).item()
    assert value==pytest.approx(.5/math.sqrt(1.04)/math.sqrt(2*math.pi),rel=.002)


@pytest.mark.parametrize('strategy',['mfkg','mfmes'])
def test_zero_negative_channels_and_finite_gradients(strategy):
    X=torch.tensor([[[.1]],[[.8]]],dtype=DTYPE,requires_grad=True)
    assert acq(strategy,rho=0)(X).abs().max()<1e-8
    pos=acq(strategy,rho=.6)(X)
    neg=acq(strategy,rho=-.6)(X)
    torch.testing.assert_close(pos,neg,atol=1e-6,rtol=1e-6)
    pos.sum().backward()
    assert X.grad.isfinite().all()


@pytest.mark.parametrize('strategy',['mfkg','mfmes'])
def test_quantitative_censoring_reduces_information(strategy):
    X=torch.tensor([[[0.]]],dtype=DTYPE)
    exact=acq(strategy,TARGET,bounds=None)(X)
    censored=acq(strategy,TARGET,bounds=(5.5,8.5))(X)
    almost_all_censored=acq(strategy,TARGET,bounds=(30.,31.))(X)
    assert censored<=exact+1e-3
    assert almost_all_censored<1e-7


def test_report_nodes_have_correct_expected_mean():
    mean=torch.tensor([6.,9.,2.],dtype=DTYPE)
    z,w=outcome_nodes(mean,torch.ones_like(mean),256,(5.5,8.5))
    torch.testing.assert_close(w.sum(-1),torch.ones_like(mean))
    assert (z*w).sum(-1).abs().max()<1e-5


@pytest.mark.parametrize('relation',['eq','lt','gt','interval'])
def test_quantitative_training_and_acquisition_share_absolute_pkd(relation):
    import math
    from tasks.minibinder.bo.modeling.observations import assay_history_row
    kd={'unit':'nM','relation':relation}
    kd.update({'lower':10.,'upper':100.} if relation=='interval' else {'value':100.})
    row=assay_history_row(0,'A'*40,'purified_affinity',{'kd':kd})
    if relation=='eq':assert row[2]==pytest.approx(7.)
    elif relation=='lt':assert row[3]==pytest.approx(7.) and math.isinf(row[4])
    elif relation=='gt':assert row[4]==pytest.approx(7.) and math.isinf(row[3])
    else:assert row[3:]==pytest.approx([7.,8.])


def test_cost_gate_threshold_and_errors():
    assert cost_decision(.002,1)['decision']=='compute'
    assert cost_decision(.0005,1)['decision']=='below_reference'
    assert cost_decision(.001,1)['decision']=='below_reference'
    assert cost_decision(0,0)['decision']=='zero_value'
    assert cost_decision(.002,0)['ratio'] is None
    assert cost_decision(.001,1,.001)['decision']=='uncertain'
    with pytest.raises(ArithmeticError):cost_decision(float('nan'),1)


def test_configurable_ratio_threshold_and_scaled_error():
    assert cost_decision(.0005,1,target_cost=4000)['decision']=='compute'
    decision=cost_decision(.0005,1,target_cost=4000,ratio_threshold=2)
    assert decision['ratio']==2 and decision['decision']=='below_reference'
    assert decision['difference']==0 and decision['ratio_threshold']==2
    assert cost_decision(.0006,1,0,.3,target_cost=4000,ratio_threshold=2)['decision']=='uncertain'
    for bad in (0,-1,float('inf'),float('nan')):
        with pytest.raises(ArithmeticError):cost_decision(1,1,ratio_threshold=bad)


@pytest.mark.parametrize('strategy',['mfkg','mfmes'])
def test_ratio_threshold_unified_entrypoint(strategy,capsys):
    import json
    from tasks.minibinder.ldm_task.procedure import parse_args
    from tasks.minibinder.bo.runtime.runner import run_campaign
    argv=['--method','sequence_bo','--backend','mock','--compute-acquisition',strategy,
          '--quantitative-cost','4000','--mf-ratio-threshold','2','--dry-run']
    assert run_campaign(parse_args(argv))==0
    settings=json.loads(capsys.readouterr().out)
    assert settings['cost_ratio']==4000 and settings['threshold']==2
    for invalid in ('0','-1','nan','inf'):
        with pytest.raises(SystemExit):parse_args(argv+['--mf-ratio-threshold',invalid])


def test_pending_and_query_batch_invariance():
    gp=ToyGP(.6)
    X=torch.tensor([[[0.]],[[1.]]],dtype=DTYPE)
    base=Information(gp,'local',42,vector_inputs=True)
    pending=Information(gp,'local',42,[(X[0,0],None)],vector_inputs=True)
    a=MultiFidelityValue(base,'mfkg',COMPUTE,X[:,0],integration=128)
    b=MultiFidelityValue(pending,'mfkg',COMPUTE,X[:,0],integration=128)
    torch.testing.assert_close(a(X[:1])[0],a(X)[0])
    assert b(X[:1])<a(X[:1])


@pytest.mark.parametrize('policy,expected', [('midpoint','compute'),('optimistic','compute'),('pessimistic','below_reference')])
def test_finite_uncertainty_fallback(policy,expected):
    d=cost_decision(.0011,1,.0005)
    assert d['decision']=='uncertain'
    r=resolve_uncertain(d,policy)
    assert r['decision']==expected and r['numerical_uncertainty']
    assert resolve_uncertain(cost_decision(0,0),policy)['decision']=='zero_value'


def test_paired_mes_error_and_fixed_precision_problem(monkeypatch):
    from tasks.minibinder.bo.policies import multi_fidelity as mf
    posterior=Information(ToyGP(.6),'local',42,vector_inputs=True)
    sites=torch.tensor([[0.],[1.]],dtype=DTYPE)
    x=sites[:1,None]
    c=MultiFidelityValue(posterior,'mfmes',COMPUTE,sites,samples=128,integration=32)
    q=MultiFidelityValue(posterior,'mfmes',TARGET,sites,samples=128,integration=32)
    d=paired_estimate(c,q,x,x,target_cost=10)
    _,vc=c._mes(x,32);_,vq=q._mes(x,32)
    expected=float(2*(10*vc-vq).std(-1)/math.sqrt(128))
    assert d['sampling_error']==pytest.approx(expected)
    seen=[]
    def ambiguous(c,q,cx,qx,**kw):
        assert c.posterior is posterior and q.posterior is posterior
        torch.testing.assert_close(c.sites,sites)
        torch.testing.assert_close(cx,x)
        torch.testing.assert_close(c.maxima,q.maxima)
        seen.append((len(c.maxima),c.integration))
        return cost_decision(.0011,1,.0005)
    monkeypatch.setattr(mf,'paired_estimate',ambiguous)
    r=refine_comparison(posterior,'mfmes',sites,x,x)
    assert seen==[(128,32),(512,64),(2048,128)]
    assert r['decision']=='compute' and r['fallback_policy']=='midpoint'


def test_ambiguous_six_rounds_continue_and_keep_queued_request(tmp_path, monkeypatch):
    import json
    from tasks.minibinder.bo.runtime import adaptive as runner
    from tasks.minibinder.ldm_task.procedure import parse_args
    from tasks.minibinder.bo.runtime.runner import run_campaign
    count=0
    def ambiguous(*a,**kw):
        nonlocal count
        count+=1
        # First proposed request survives the second slot's stop decision.
        d=cost_decision(.0011 if count==1 else .0009,1,.0005)
        return resolve_uncertain(d,'midpoint')
    monkeypatch.setattr(runner,'refine_comparison',ambiguous)
    args=parse_args(['--method','sequence_bo','--backend','mock','--out-dir',str(tmp_path/'run'),
        '--per-round','1','--compute-acquisition','mfmes','--compute-ceiling','10','--bo-compute-workers','2',
        '--bo-restarts','1','--bo-maxiter','1','--bo-fit-steps','2',
        '--bo-mf-representers','4','--bo-mf-samples','8','--bo-mf-quadrature','16'])
    assert run_campaign(args)==0
    data=json.loads((args.out_dir/'sequence-bo-result.json').read_text())
    assert len(data['rounds'])==6 and data['compute_attempts']==1
    assert all(len(r['wet'])==1 for r in data['rounds'])


def test_prior_matrix_validated_before_hub(tmp_path):
    import json
    from tasks.minibinder.ldm_task.procedure import parse_args
    matrix=tmp_path/'prior.json'
    matrix.write_text(json.dumps([[1,.2,-.1],[.2,1,.1],[-.1,.1,1]]))
    args=parse_args(['--method','sequence_bo','--backend','mock','--compute-acquisition','mfkg','--bo-prior-matrix',str(matrix)])
    assert args.bo_prior_matrix[0][2]==-.1
    matrix.write_text(json.dumps([[1,1,1],[1,1,1],[1,1,1]]))
    with pytest.raises(SystemExit):
        parse_args(['--method','sequence_bo','--backend','mock','--compute-acquisition','mfkg','--bo-prior-matrix',str(matrix)])


@pytest.mark.parametrize('strategy',['mfkg','mfmes'])
@pytest.mark.parametrize('components',[1,2,3])
def test_two_round_runner_logs_requests_and_refits(tmp_path,strategy,components):
    import json
    from tasks.minibinder.ldm_task.procedure import parse_args
    from tasks.minibinder.bo.runtime.runner import run_campaign
    schedule=tmp_path/'schedule.json'
    schedule.write_text(json.dumps([{'assay':a,'quota':2} for a in ('supernatant_binding','purified_affinity')]))
    args=parse_args(['--method','sequence_bo','--backend','mock','--out-dir',str(tmp_path/'run'),
        '--schedule',str(schedule),'--compute-acquisition',strategy,'--compute-ceiling','1',
        '--bo-components',str(components),
        '--bo-restarts','2','--bo-maxiter','2','--bo-fit-steps','3',
        '--bo-mf-representers','4','--bo-mf-samples','64','--bo-mf-quadrature','64','--bo-refit-every','1',
        '--quantitative-cost','4000','--mf-ratio-threshold','1.5'])
    assert run_campaign(args)==0
    result=json.loads((args.out_dir/'sequence-bo-result.json').read_text())
    assert len(result['rounds'])==2
    assert result['compute_attempts']<=1
    events=[json.loads(line) for line in (args.out_dir/'bo-events.jsonl').read_text().splitlines()]
    decisions=[e for e in events if e['event']=='decision']
    assert decisions and decisions[0]['target_cost']==4000
    assert all(e['ratio_threshold']==1.5 for e in decisions)
    settings=json.loads((args.out_dir/'sequence-bo-config.json').read_text())
    assert settings['cost_ratio']==4000 and settings['threshold']==1.5
    assert all(e['reference_is_hypothetical'] for e in decisions)
    assert any(e['event']=='wet_submitted' for e in events)
