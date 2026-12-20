"""Kernel closure, reference agreement, and offline evaluation contracts."""
import json
from pathlib import Path
import torch
import numpy as np
import pytest

from tasks.minibinder.bo.modeling.boss_ssk import BossPanelKernel, gram_orders
from tasks.minibinder.bo.modeling.composite import PanelSimilarity, LearnedMixture, ScaledProduct
from tasks.minibinder.repro.diagnostics.kernel_benchmark import (
    METHODS, experiment_factors, make_splits, session_splits, scores,
)


def test_boss_official_values_and_match_gradients():
    ref=json.loads((Path(__file__).parent/"fixtures/boss_ssk_f19eaf7.json").read_text())
    x=torch.arange(len(ref['sequences'])).double()[:,None]
    for case in ref['cases']:
        k=BossPanelKernel(gram_orders(ref['sequences'],case['gap']),case['gap'])
        with torch.no_grad():k.raw_match.copy_(torch.tensor(np.log(case['match']/(1-case['match']))))
        value=k(x).to_dense()
        np.testing.assert_allclose(value.detach(),case['gram'],atol=1e-12)
        value.sum().backward()
        expected=np.sum(case['match_gradient'])*case['match']*(1-case['match'])
        assert float(k.raw_match.grad)==pytest.approx(expected,abs=1e-10)


def test_boss_split_equals_normalized_segment_sum_and_permutation():
    ss=['AACDDAAC','ACDADAAC','DACAACDA','ACDAAC','AAACDAACDA']
    x=torch.arange(len(ss)).double()[:,None]
    grams=gram_orders(ss,.5,4);k=BossPanelKernel(grams,.5)
    expected=sum(BossPanelKernel(g[None],.5)(x).to_dense() for g in grams)/4
    torch.testing.assert_close(k(x).to_dense(),expected)
    order=[4,2,0,1,3]
    other=BossPanelKernel(gram_orders([ss[i] for i in order],.5,4),.5)(x).to_dense()
    torch.testing.assert_close(other,k(x).to_dense()[order][:,order])
    assert torch.linalg.eigvalsh(other).min()>-1e-10


@pytest.mark.parametrize('kind',[LearnedMixture,ScaledProduct])
def test_combinations_positive_semidefinite_and_differentiable(kind):
    x=torch.arange(4).double()[:,None]
    a=np.array([[1,0],[1,1],[0,1],[-1,1]],dtype=float);a/=np.linalg.norm(a,axis=1)[:,None]
    g=a@a.T
    k=kind([PanelSimilarity(g),PanelSimilarity(2*(1-g),radial=True)],['linear','radial'])
    matrix=k(x).to_dense()
    torch.testing.assert_close(matrix.diag(),torch.ones(4,dtype=torch.float64))
    assert torch.linalg.eigvalsh(matrix).min()>-1e-10
    matrix.sum().backward()
    assert torch.isfinite(k.logits.grad).all()
    assert k.logits.grad.abs().sum()>0


def test_split_blocks_heldout_neighbors_and_every_channel():
    distance=np.ones((10,10));np.fill_diagonal(distance,0)
    distance[0,1]=distance[1,0]=.02
    data={'rows':[dict(index=i,channel=c,sources=[{'session':'reserved' if i==0 else 'dev'}])
                  for i in range(10) for c in range(3)]}
    splits,groups=make_splits(data,distance,'reserved')
    for name,(train,test) in splits.items():
        assert not train&test
        if not name.startswith('sequence'):
            assert not set(groups[list(train)])&set(groups[list(test)])
        assert 0 not in train and 1 not in train


def test_censored_prediction_is_probability_not_point_density():
    rows=[dict(channel=2,value=None,lower=8.5,upper=None),dict(channel=2,value=7.,lower=None,upper=None)]
    result=scores(rows,np.array([9.,7.]),np.array([.1,.1]))['2']
    assert result['exact_n']==1 and result['exact_rmse']==0
    assert result['top32_hits']==1
    assert np.isfinite(result['negative_log_predictive'])


def test_every_complete_session_rotates_and_shared_sequences_cannot_leak():
    rows=[]
    for name, offset in [('astra',0),('carbon',32),('deepseek',64)]:
        for i in range(offset,offset+32):
            for channel in range(3):
                rows.append(dict(index=i,channel=channel,sources=[dict(session=name)]))
    rows[0]['sources'].append(dict(session='carbon'))
    data=dict(rows=rows)
    distances=np.ones((96,96));np.fill_diagonal(distances,0)
    splits,_=make_splits(data,distances)
    mapping=session_splits(data)
    assert set(mapping.values())=={'astra','carbon','deepseek'}
    for key, name in mapping.items():
        train,test=splits[key]
        held={r['index'] for r in rows if any(s['session']==name for s in r['sources'])}
        assert test==held
        assert train.isdisjoint(held)
        assert train|test==set(range(96))


def test_result_metadata_separates_channel_model_from_sequence_kernel():
    descriptions={m:experiment_factors(m) for m in METHODS}
    assert sum(d['channel_model']=='icm' for d in descriptions.values())==12
    mixture=descriptions['mixture_icm']; lmc=descriptions['mixture_lmc']
    assert mixture['component_kernels']==lmc['component_kernels']
    assert mixture['lmc_components']==1 and lmc['lmc_components']==5
    assert mixture['comparison_group']!=lmc['comparison_group']
    assert lmc['sequence_kernel']=='heterogeneous_component_basis'
    with pytest.raises(ValueError,match='unknown benchmark configuration'):
        experiment_factors('independent_not_yet_run')
