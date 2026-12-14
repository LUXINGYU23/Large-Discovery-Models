from tasks.minibinder.repro.reports.research_comparison import quantitative_summary


def row(relation,value=None,**kw):
    return dict(kind='minibinder.assay',round=4,state='SUCCEEDED',outcome='valid',
                measurement={'kd':dict(relation=relation,unit='nM',**({'value':value} if value is not None else {}),**kw)})


def test_median_keeps_censoring_and_unknown_hit():
    result=quantitative_summary([row('lt',3.16),row('lt',3.16),row('eq',30)])
    assert result['median']=='≤3.16 nM' and result['hits']==3 and result['exact']==1
    result=quantitative_summary([row('interval',lower=50,upper=150),row('gt',3160)])
    assert result['hits']==0 and result['uncertain_hits']==1


def test_only_last_three_valid_rounds_and_unit_conversion():
    records=[row('eq',50),dict(row('eq',.01),round=3),dict(row('eq',1),outcome='qc_failed')]
    records[0]['measurement']['kd'].update(unit='uM',value=.05)
    result=quantitative_summary(records)
    assert result['valid']==1 and result['hits']==1 and result['median']=='50 nM'
    assert quantitative_summary([])['median']=='待回'
