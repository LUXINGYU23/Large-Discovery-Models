"""One run-level Kd objective reaches the policies, Agent and public statistics."""
from dataclasses import replace
import time
import numpy as np
import pytest
from tasks.minibinder.bo.settings import ExperimentSettings, hit_objective
from tasks.minibinder.bo.policies.portfolio import priority
from tasks.minibinder.bo.policies.rollout import trajectory, select_batch
from tasks.minibinder.bo.modeling.conditioning import GaussianState
from tasks.minibinder.ldm_task.procedure import parse_args
from tasks.minibinder.research.evidence import research_contract
from tasks.minibinder.repro.reports.research_comparison import quantitative_summary


@pytest.mark.parametrize('threshold,pkd',[(10,8),(100,7),(20,9-np.log10(20))])
def test_public_runtime_parameter_for_bo_and_pure(threshold,pkd):
    for argv in (['--method','pure','--backend','wet','--llm-agent','pure'],
                 ['--method','sequence_bo','--backend','mock','--compute-acquisition','mfkg']):
        a=parse_args(argv+['--bo-hit-kd-nm',str(threshold)])
        assert a.bo_hit_kd_nm==threshold
    settings=ExperimentSettings(hit_kd_nm=threshold)
    assert settings.hit_pkd==pytest.approx(pkd)
    for horizon in ('one_step','remaining_rounds'):
        assert research_contract(settings,horizon)['purified_objective']==hit_objective(threshold)


@pytest.mark.parametrize('value',['0','-1','nan','inf'])
def test_invalid_target_rejected_for_pure_too(value):
    with pytest.raises(SystemExit):parse_args(['--llm-agent','pure','--bo-hit-kd-nm',value])


def test_threshold_changes_final_ranking_and_rollout_hits():
    mu=np.array([7.5,7.8]);var=np.array([.01,1.])
    assert np.argmax(priority(mu,var,'hit_probability',7))==0
    assert np.argmax(priority(mu,var,'hit_probability',8))==1
    state=GaussianState(np.r_[np.zeros(2),mu],np.diag(np.r_[np.ones(2),var]))
    for nm,expected in [(100,0),(10,1)]:
        cfg=ExperimentSettings(hit_kd_nm=nm)
        assert select_batch(state,2,2,1,final=True,final_policy='hit_probability',hit_pkd=cfg.hit_pkd)==[expected]
    truth=np.r_[np.zeros(2),[7.5,8.5]]
    for pkd,hits in [(7,2),(8,1)]:
        result=trajectory(state,truth,np.zeros((6,2)),2,6,quota=2,hit_pkd=pkd,final_policy='hit_probability')
        assert result['purified_hits_by_round']=={'6':hits}


def test_one_step_uses_runtime_threshold_with_same_posterior():
    from test_minibinder_one_step import problem
    from tasks.minibinder.bo.policies import one_step
    p=problem(rho=0)
    draws=one_step.worlds(p,4,42)
    values=[]
    for nm in (100,10):
        p['settings']=replace(p['settings'],hit_kd_nm=nm)
        values.append(one_step.values(p,{'none':None},draws,time.monotonic()+5)['none'])
    assert np.all(values[0]>values[1])


def test_public_hit_statistics_respect_limits_and_parameter():
    rows=[]
    for rel,value in [('eq',10),('eq',50),('lt',3.16),('gt',5)]:
        rows.append(dict(kind='minibinder.assay',round=4,state='SUCCEEDED',outcome='valid',
                         measurement={'kd':dict(relation=rel,value=value,unit='nM')}))
    assert quantitative_summary(rows,10)['hits']==2
    assert quantitative_summary(rows,100)['hits']==3
    assert quantitative_summary(rows,10)['uncertain_hits']==1
