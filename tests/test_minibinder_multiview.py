import math

import pytest

from tasks.minibinder.repro.reports.multiview import bounds, hits, quality, diversity


def row(relation, **kw):
    return {'kd_nm': {'relation':relation, **kw}}


def test_censoring_thresholds_and_quantile_bounds():
    assert hits({'relation':'gt','value':10},10)==(0,0)
    assert hits({'relation':'ge','value':10},10)==(0,1)
    assert hits({'relation':'lt','value':3.16},10)==(1,1)
    assert hits({'relation':'interval','lower':5,'upper':20},10)==(0,1)
    q=quality([row('lt',value=3.16),row('eq',value=10),row('eq',value=30),row('gt',value=1000)])
    assert q['quantiles']['0.5']==[20,20]
    assert q['hits']['10']==[2,2]
    assert q['quantiles']['0.9'][1]==math.inf
    assert quality([row('lt',value=3.16)]*4)['quantiles']['0.5']==[0,3.16]


def test_diversity_duplicates_and_full_linkage():
    r=diversity(['AAAA','AAAA','AAAT','TTTT'])
    assert (r['n'],r['unique'],r['duplicates'])==(4,3,1)
    assert r['clusters']['0.8']['count']==3
    assert r['clusters']['0.8']['expected_clusters_sample']==3
    assert r['nearest_similarity_median']==pytest.approx(.75)
    assert bounds({'relation':'eq','value':10})==(10,10)
