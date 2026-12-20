import copy
import json
import math
from pathlib import Path
from unittest.mock import patch

import gpytorch
import numpy as np
import pytest
import torch

from tasks.minibinder.bo.modeling.composite import PanelSimilarity
from tasks.minibinder.bo.modeling.gp import NumericGP, Readouts
from tasks.minibinder.repro.diagnostics.round_replay_data import build_manifest
from tasks.minibinder.repro.diagnostics.round_replay_model import dense_fit
from tasks.minibinder.repro.diagnostics.round_replay_metrics import evaluate, hit_label
from tasks.minibinder.repro.diagnostics.kernel_factorial import component_kernels, MEANS, PRIOR

torch.set_num_threads(1)


def base():
    return PanelSimilarity(np.array([[1,.4,.2],[.4,1,.3],[.2,.3,1]]))


def test_all_observed_sites_not_cartesian():
    gp,_ = dense_fit([[0,0,.2,-math.inf,math.inf],[1,1,1.,-math.inf,math.inf],
        [0,0,.3,-math.inf,math.inf]],base(),'icm',2,settings=dict(min_steps=2,max_steps=2))
    assert gp.variational_strategy.inducing_points.tolist()==[[0,0],[1,1]]
    assert gp.variational_strategy._variational_distribution.variational_mean.numel()==2
    assert gp.correlations()[0][0][2]==pytest.approx(.25,abs=1e-12)
    assert gp.correlations()[0][1][2]==pytest.approx(.7,abs=1e-12)


def test_independent_ignores_other_labels():
    settings=dict(min_steps=5,max_steps=5)
    a=[[0,0,.2,-math.inf,math.inf],[1,1,1.,-math.inf,math.inf]]
    b=copy.deepcopy(a); b[0][2]=999
    ga,_=dense_fit(a,base(),'independent',1,settings=settings)
    gb,_=dense_fit(b,base(),'independent',1,settings=settings)
    x=torch.tensor([[0,0],[2,0]],dtype=torch.float64)
    assert torch.equal(ga(x).mean,gb(x).mean)
    assert torch.equal(ga(x).variance,gb(x).variance)


def test_empty_prior_no_fitting():
    with patch('torch.optim.Adam',side_effect=AssertionError('empty fit')):
        gp,record=dense_fit([],base(),'lmc3',2)
    x=torch.tensor([[0,1],[1,2]],dtype=torch.float64); q=gp(x)
    from scipy.special import ndtr
    assert ndtr(q.mean[0].item()/math.sqrt(1+q.variance[0].item()))==pytest.approx(.05)
    assert q.mean[1].item()==5.5
    assert record['status']=='prior_only'


@pytest.mark.parametrize('parts',[2,3])
def test_matched_initial_covariance(parts):
    predictions=[]
    for model in (f'icm_ms{parts}',f'lmc{parts}'):
        kernels,_=component_kernels(base(),model)
        gp=NumericGP(len(kernels),base_kernels=kernels,active_channels=[],prior_matrix=PRIOR)
        x=torch.tensor([[0,0],[1,1],[2,2]],dtype=torch.float64)
        predictions.append(gp(x).covariance_matrix)
    assert torch.allclose(*predictions,atol=1e-12)


def test_full_variational_represents_exact_gaussian_posterior():
    kernel=base(); x=torch.tensor([[0,0],[1,0]],dtype=torch.float64)
    gp=NumericGP(1,base_kernels=[kernel],num_channels=1,active_channels=[0],prior_matrix=[[1.]],
                 observed_positions=x,channel_means=[0.])
    gp(x)  # Initialize whitened q.
    K=gp.forward(x).covariance_matrix.detach()+torch.eye(2,dtype=torch.float64)*1e-6
    L=torch.linalg.cholesky(K); y=torch.tensor([.5,-.3],dtype=torch.float64); noise=.2**2
    S=torch.linalg.inv(torch.eye(2,dtype=torch.float64)+L.T@L/noise)
    m=S@L.T@y/noise
    with torch.no_grad():
        vd=gp.variational_strategy._variational_distribution
        vd.variational_mean.copy_(m); vd.chol_variational_covar.copy_(torch.linalg.cholesky(S))
    gp.eval(); gp.variational_strategy._clear_cache()
    test=torch.tensor([[2,0]],dtype=torch.float64)
    cross=gp.kernels[0](test,x).to_dense().detach()
    exact_mean=cross@torch.linalg.solve(K+noise*torch.eye(2,dtype=torch.float64),y)
    exact_var=1-cross@torch.linalg.solve(K+noise*torch.eye(2,dtype=torch.float64),cross.T)
    assert torch.allclose(gp(test).mean,exact_mean,atol=5e-6)
    assert torch.allclose(gp(test).variance,exact_var.flatten(),atol=5e-6)


def test_status_and_best_state():
    rows=[[0,1,1.,-math.inf,math.inf]]
    _,r=dense_fit(rows,base(),'icm',1,settings=dict(min_steps=2,max_steps=6,check_every=1,patience=3,relative_tolerance=100.))
    assert r['status']=='converged' and r['steps']==4
    _,r=dense_fit(rows,base(),'icm',1,settings=dict(min_steps=2,max_steps=2))
    assert r['status']=='max_steps'
    _,r=dense_fit(rows,base(),'icm',1,settings=dict(timeout_seconds=0))
    assert r['status']=='timeout'


def protocol():
    return dict(provider='mock.test',version='1',config={'fingerprint':'test'},conditions=None)


def row(id,seq,ch,round,value):
    return dict(id=id,session='s',sequence=seq,channel=ch,round=round,state='SUCCEEDED',outcome='valid',
        protocol=protocol(),compute_score=value if ch==0 else None,
        measurement={'binding_detected':bool(value)} if ch==1 else {'kd':dict(relation='eq',unit='nM',value=value)},repeat_id=0)


def source(tmp_path, future_value=50):
    data=dict(version='test',exclusions=[],episodes=[dict(session='s',round=4,target_channel=2,cutoff=100,
        evidence='node.json',visibility_basis='immutable_wet_frozen_checkpoint',
        train=[row('c','A'*40,0,1,.2),row('b','C'*40,1,1,1)],
        test=[row('q','D'*40,2,4,future_value)])])
    path=tmp_path/'source.json';path.write_text(json.dumps(data));return path,data


def small_manifest(src,out):
    with patch('tasks.minibinder.repro.diagnostics.round_replay_data.CHANNEL_MODELS',('independent','icm')), \
         patch('tasks.minibinder.repro.diagnostics.round_replay_data.SEQUENCE_KERNELS',('kmer',)):
        return build_manifest(src,out,seeds=[42])


def test_selected_gated_kernel_manifest(tmp_path):
    from tasks.minibinder.repro.diagnostics.kernel_benchmark import GATED_SUBSETS
    p,_ = source(tmp_path)
    m = build_manifest(p,tmp_path/'selected',seeds=[42],
                       sequence_kernels=list(GATED_SUBSETS),channel_models=['icm'])
    assert {c['kernel'] for c in m['cells']} == set(GATED_SUBSETS)
    assert {c['model'] for c in m['cells']} == {'icm'}
    assert len(m['cells']) == 6*len(GATED_SUBSETS)
    with pytest.raises(ValueError,match='kernel selection'):
        build_manifest(p,tmp_path/'bad-selection',sequence_kernels=['typo'])


@pytest.mark.parametrize('name', ['gated_kmer_splitssk_protbert','gated_kmer_splitssk',
                                 'gated_kmer_protbert','gated_splitssk_protbert',
                                 'gated_no_full_ssk','gated_no_hamming'])
def test_gated_subset_factory_and_fit(tmp_path,name):
    from tasks.minibinder.repro.diagnostics.kernel_benchmark import kernels_for,GATED_SUBSETS
    from tasks.minibinder.bo.modeling.boss_ssk import gram_orders
    np.save(tmp_path/'splitssk05.npy',gram_orders(['ACDE'*10,'ACDF'*10,'WYKL'*10],gap=.5,splits=4))
    np.save(tmp_path/'ssk05.npy',gram_orders(['ACDE'*10,'ACDF'*10,'WYKL'*10],gap=.5,splits=1))
    np.savez(tmp_path/'hamming.npz',distance=np.ones((3,3))-np.eye(3),mask=np.ones((3,3)))
    gram=np.array([[1,.4,.2],[.4,1,.3],[.2,.3,1.]])
    feats={k:gram for k in ('kmer','k2','k3','gap')}
    feats['composition_features']=np.eye(3)
    kernel=kernels_for(name+'_icm',feats,np.eye(3),range(3),tmp_path)[0]
    assert kernel.names==GATED_SUBSETS[name]
    x=torch.tensor([[0,0],[1,0],[2,0]],dtype=torch.float64)
    actual=kernel(x).to_dense()
    expected=torch.ones_like(actual)
    for part in kernel.parts: expected*=.5+.5*part(x).to_dense()
    assert torch.allclose(actual,expected)
    assert torch.allclose(actual.diag(),torch.ones(3,dtype=torch.float64))
    assert torch.linalg.eigvalsh(actual).min()>-1e-10
    gp,_=dense_fit([[0,0,.2,-math.inf,math.inf],[1,1,1.,-math.inf,math.inf]],
                   kernel,'icm',2,settings=dict(min_steps=2,max_steps=2))
    assert gp(x).mean.isfinite().all()
    assert all(0<g<1 for g in kernel.weights().values())


def test_full_ssk_hamming_factorial_basis():
    from tasks.minibinder.repro.diagnostics.kernel_benchmark import GATED_SUBSETS,PARTS
    full=set(PARTS)
    assert set(GATED_SUBSETS['gated_no_full_ssk'])==full-{'ssk05'}
    assert set(GATED_SUBSETS['gated_no_hamming'])==full-{'hamming'}
    assert set(GATED_SUBSETS['gated_kmer_splitssk_protbert'])==full-{'ssk05','hamming'}


def test_gated_factorial_paired_loss_reductions():
    from tasks.minibinder.repro.reports.round_replay import gated_factorial_effects
    losses={'product':1.,'gated_no_full_ssk':3.,'gated_no_hamming':4.,
            'gated_kmer_splitssk_protbert':5.}
    cells=[dict(protocol_signature='p',round=5,condition='Q+B+C64',model='icm',case='c',seed=seed,
                kernel=name,metrics={'nll':value},fit_status='max_steps')
           for seed in (42,43) for name,value in losses.items()]
    effects={r['effect']:r for r in gated_factorial_effects(cells)}
    assert effects['full_ssk_with_hamming']['mean_gain']==2
    assert effects['hamming_with_full_ssk']['mean_gain']==3
    assert effects['interaction']['mean_gain']==1
    assert all(r['cases']==1 and r['paired_initializations']==2 for r in effects.values())
    assert all(r['fit_filter']=='budget' for r in effects.values())
    assert gated_factorial_effects(cells[:3])==[]


def test_future_labels_do_not_change_fit_jobs(tmp_path):
    p,_=source(tmp_path); a=small_manifest(p,tmp_path/'a')
    p,_=source(tmp_path,1000); b=small_manifest(p,tmp_path/'b')
    assert a['jobs']==b['jobs']
    assert a['episodes'][0]['test']!=b['episodes'][0]['test']
    jobs={c['job'] for c in a['cells'] if c['model']=='independent'}
    assert len(jobs)==1
    contexts={j['context_hash'] for j in a['jobs']}; assert len(contexts)==1


def test_future_training_and_unknown_protocol_rejected(tmp_path):
    p,d=source(tmp_path); d['episodes'][0]['train'].append(row('future','E'*40,2,4,1));p.write_text(json.dumps(d))
    m=small_manifest(p,tmp_path/'bad');assert not m['episodes']
    assert 'future wet' in m['exclusions'][-1]['reason']


def test_duplicates_failures_and_nested_prefix(tmp_path):
    p,d=source(tmp_path); ep=d['episodes'][0]
    ep['train']=[row('c'+str(i),str(i),0,1,i/64) for i in range(64)]
    ep['train'] += [copy.deepcopy(ep['train'][0])]
    failed=row('fail','X'*40,0,1,.2);failed['state']='FAILED';ep['train'].append(failed)
    p.write_text(json.dumps(d)); m=small_manifest(p,tmp_path/'a')
    cells={c['condition']:c for c in m['cells'] if c['model']=='icm'}
    assert cells['Q+C32']['counts']['0']==32 and cells['Q+C64']['counts']['0']==64
    assert set(cells['Q+C32']['selected_ids']) < set(cells['Q+C64']['selected_ids'])
    assert len(m['episodes'][0]['exclusions'])==2


def test_ambiguous_censored_values_and_metrics():
    rows=[dict(channel=2,value=8.,lower=None,upper=None),dict(channel=2,value=None,lower=7.,upper=9.),
          dict(channel=2,value=None,lower=9.,upper=None),dict(channel=2,value=None,lower=None,upper=7.)]
    m=evaluate(rows,[8,8,8,8],[1,1,1,1])
    assert m['hits']['10.0']['decidable']==3
    assert m['hits']['10.0']['ambiguous']==1
    assert 'top32' not in str(m)
    assert m['exact_n']==1 and math.isfinite(m['nll'])


def test_likelihood_censoring_finite_gradient():
    mu=torch.tensor([0.,7.,7.,7.,7.],dtype=torch.float64,requires_grad=True)
    dist=gpytorch.distributions.MultivariateNormal(mu,torch.eye(5,dtype=torch.float64))
    rows=torch.tensor([[1,0,-math.inf,math.inf],[2,math.nan,-math.inf,8],
        [2,math.nan,6,math.inf],[2,math.nan,6,8],[2,7,-math.inf,math.inf]],dtype=torch.float64)
    loss=Readouts().expected_log_prob(rows,dist).sum();loss.backward()
    assert loss.isfinite() and mu.grad.isfinite().all()


def test_pooled_design_ignores_session_and_ingestion_order(tmp_path):
    from tasks.minibinder.repro.diagnostics.small_data_design import make_cases
    rows=[]
    for ch,n in [(0,80),(1,120),(2,110)]:
        for i in range(n):
            r=row(f'{ch}-{i}',f'sequence-{i}',ch,99 if i%2 else 1,.2 if ch==0 else 1 if ch==1 else 10)
            r['session']=f'collection-{i%7}'
            r['protocol']['provider']='local.ipsae' if ch==0 else 'mock.prodigy'
            rows.append(r)
    src=tmp_path/'pool.json';src.write_text(json.dumps(dict(measurements=rows,exclusions=[])))
    a=make_cases(src,tmp_path/'a.json',seeds=[42])
    src.write_text(json.dumps(dict(measurements=list(reversed(rows)),exclusions=[])))
    b=make_cases(src,tmp_path/'b.json',seeds=[42])
    assert a['episodes']==b['episodes']
    assert len(a['episodes'])==6
    for e in a['episodes']:
        ch=e['target_channel'];test={r['sequence'] for r in e['test']}
        assert not test & {r['sequence'] for r in e['train'] if r['channel']==ch}
        assert len([r for r in e['train'] if r['channel']==0])==64
    assert len([r for r in a['episodes'][3]['train'] if r['channel']==1])==96


def test_report_retains_incremental_B_with_fixed_C(tmp_path):
    from tasks.minibinder.repro.reports.round_replay import report
    test=[dict(index=0,sequence='s',channel=2,value=8.,lower=None,upper=None)]
    ep=dict(id='e',session='pooled-test-split42',round=5,scoring_family='test',
            visibility_basis='random_paired_design',train=[],test=test)
    cells=[]
    for i,(condition,b) in enumerate([('Q+C32',0),('Q+B+C32',96)]):
        cells.append(dict(episode='e',job=str(i),condition=condition,model='icm',kernel='kmer',seed=42,
                          counts={'0':32,'1':b,'2':32}))
    (tmp_path/'manifest.json').write_text(json.dumps(dict(episodes=[ep],cells=cells,jobs=[{},{}],
        thresholds_nm=[10.,100.],source_design_version='test',manifest_sha256='test',exclusions=[])))
    (tmp_path/'results').mkdir()
    for i,mu in enumerate([7.,8.]):
        (tmp_path/'results'/f'{i}.json').write_text(json.dumps(dict(id=str(i),status='converged',
            predictions=[dict(index=0,mean=mu,variance=1.)],elapsed_seconds=1.,fit={'steps':200})))
    summary=report(tmp_path)
    assert summary['paired_converged']==1
    assert summary['effects'][0]['gain']>0
