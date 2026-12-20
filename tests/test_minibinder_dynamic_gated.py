import math
from types import SimpleNamespace
import numpy as np
import torch
from tasks.minibinder.bo.modeling.dynamic_gated import DynamicRepresentation, PARTS, NAME
from tasks.minibinder.bo.modeling.boss_ssk import gram_orders, BossPanelKernel
from tasks.minibinder.bo.modeling.composite import PanelSimilarity, ScaledProduct
from tasks.minibinder.bo.modeling.gp import fit, inputs
from tasks.minibinder.bo.modeling.posterior import FrozenPosterior


def embeddings(ss):
    return np.array([[s.count(a) for a in 'ACDEFG']+[len(s),sum(map(ord,s))%17] for s in ss],dtype=float)


def test_dynamic_matches_frozen_four_parts_and_extension(tmp_path):
    from scipy.spatial.distance import cdist
    ss = ['ACDE'*10,'ACDF'*10,'ACDE'*11,'GGAA'*10]
    rep = DynamicRepresentation(embedding_fn=embeddings,model_cache=tmp_path)
    x = torch.stack([rep.hard(s) for s in ss])
    kernel = rep.kernel()
    z = embeddings(ss); z=(z-z.mean(0))/z.std(0).clip(.01)
    dist=cdist(z,z,'sqeuclidean'); med=np.median(dist[dist>1e-12])
    count=np.array([rep.raw[s]['kmer'] for s in ss])
    h=np.zeros((4,4)); mask=np.zeros((4,4))
    for i,a in enumerate(ss):
        for j,b in enumerate(ss):
            if len(a)==len(b): h[i,j]=sum(u!=v for u,v in zip(a,b))/len(a);mask[i,j]=1
    offline=ScaledProduct([PanelSimilarity(count@count.T),BossPanelKernel(gram_orders(ss,.5,4),.5),
                           PanelSimilarity(h,radial=True,mask=mask),PanelSimilarity(dist/med,radial=True)],PARTS)
    expected=offline(x).to_dense()
    actual=kernel(x).to_dense()
    torch.testing.assert_close(actual,expected,atol=1e-11,rtol=1e-11)
    torch.testing.assert_close(kernel(x,x,diag=True),actual.diag())
    assert torch.linalg.eigvalsh(actual).min()>0
    actual.sum().backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in kernel.parameters())
    y=rep.hard('YACD'*13)
    kernel(torch.cat((x,y[None]))).to_dense()
    torch.testing.assert_close(kernel(x).to_dense(),actual)
    # A fresh registry reuses raw artifacts and never calls the encoder.
    other=DynamicRepresentation(model_cache=tmp_path,embedding_fn=lambda s: (_ for _ in ()).throw(AssertionError()))
    for s in ss: other.hard(s)
    other.prepare()
    assert len(other.raw)==4


def test_full_observed_fit_and_cold_channel_prior():
    ss=['ACDE'*10,'ACDF'*10,'GGAA'*10]
    rep=DynamicRepresentation(embedding_fn=embeddings)
    x=torch.stack([rep.hard(s) for s in ss])
    rows=[[0,0,5.5,-math.inf,math.inf],[1,1,0.,-math.inf,math.inf],
          [2,2,math.nan,6.,math.inf]]
    gp=fit(rows,1,8,base_kernels=[rep.kernel()],input_values=x,full_observed=True,
           channel_means=[5.5,-2.326174307,5.5],target_sd=.2,
           convergence=dict(lr=.03,min_steps=8,max_steps=8,timeout_s=30))
    assert len(gp.variational_strategy.inducing_points)==3
    assert gp.fit_record['status']=='max_steps'
    p=FrozenPosterior(gp)
    mu,cov=p.joint(inputs(x,2,vector=True))
    assert mu.isfinite().all() and cov.isfinite().all()
    assert torch.linalg.eigvalsh(cov).min()>0
    assert len(gp.kernels[0].base.weights())==4
    query = inputs(x.repeat(5, 1)[:, None, :], 2, vector=True)
    batch_mean, batch_cov = p.joint(query)
    for i, q in enumerate(query):
        expected_mean, expected_cov = p.joint(q)
        torch.testing.assert_close(batch_mean[i], expected_mean)
        torch.testing.assert_close(batch_cov[i], expected_cov)


def test_batched_search_cross_covariance_matches_individual_queries():
    # Search uses 16 query batches; inducing observations are unbatched.
    rep = DynamicRepresentation(embedding_fn=embeddings)
    x = torch.stack([rep.hard(s) for s in ['ACDE'*10, 'ACDF'*10, 'GGAA'*10, 'ACDE'*11]])
    kernel = rep.kernel()
    query = x.repeat(4, 1)[:, None, :]
    reference = torch.stack([kernel(q, x).to_dense() for q in query])
    actual = kernel(query, x).to_dense()
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(kernel(x, query).to_dense(), reference.transpose(-1, -2))
    # Broadcast two batch axes, without confusing them with four SSK segments.
    left, right = query.reshape(2, 8, 1, 1), x[None, None, :, :]
    torch.testing.assert_close(kernel(left, right).to_dense(), reference.reshape(2, 8, 1, 4))
    paired = x.repeat(4, 1).reshape(4, 4, 1)
    expected_diag = torch.stack([kernel(q, x, diag=True) for q in paired])
    torch.testing.assert_close(kernel(paired, x, diag=True), expected_diag)
    actual.sum().backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in kernel.parameters())


def test_runtime_shared_fit_emits_full_configuration():
    from tasks.minibinder.bo.runtime.batch import fit_posterior
    records=[]
    args=SimpleNamespace(seed=42,bo_components=1,bo_fit_steps=2000,bo_prior_correlation=.1,
        bo_prior_matrix=[[1,.15,.25],[.15,1,.7],[.25,.7,1]],bo_prior_pkd=5.5,
        bo_prior_binding_probability=.05,compute_score_protocol='esmfold2_prodigy',bo_prior_compute_mean=5.5,
        bo_full_observed=True,bo_fit_timeout=.001,bo_event_log=lambda event,**kw:records.append((event,kw)))
    rep=DynamicRepresentation(embedding_fn=embeddings)
    posterior=fit_posterior(['ACDE'*10],[[0,0,5.7,-math.inf,math.inf]],rep,args)
    assert posterior.model.fit_record['observed_positions']==1
    assert posterior.model.fit_record['status']=='timeout'
    assert records[-1][1]['gates'][0].keys()==set(PARTS)
    corr=posterior.model.correlations()[0]
    assert abs(corr[0][2]-.25)<1e-8 and abs(corr[1][2]-.7)<1e-8


def test_affinity_protocol_does_not_shadow_purified_assay(tmp_path,capsys):
    import json
    from tasks.minibinder.ldm_task.procedure import parse_args
    from tasks.minibinder.bo.runtime.runner import run_campaign
    args=parse_args(['--method','sequence_bo','--backend','prodigy','--hub-url','http://localhost:1',
        '--target-construct','fixture','--candidates',str(tmp_path/'unused.json'),
        '--compute-score-protocol','esmfold2_prodigy','--bo-prior-compute-mean','5.5',
        '--compute-acquisition','mfkg','--compute-stop-rule','remaining_rounds_batch',
        '--rollout-utility','purified_hit_fraction','--batch-gain-threshold-hits','0.1',
        '--bo-final-policy','hit_probability','--bo-acquisition-optimizer','discrete_local',
        '--bo-kernel',NAME,'--bo-full-observed','--dry-run'])
    assert run_campaign(args)==0
    settings=json.loads(capsys.readouterr().out)
    assert settings['rollout_denominator']==96
    assert settings['proxy_source']=='Hub ESMFold2 + PRODIGY pKd'
