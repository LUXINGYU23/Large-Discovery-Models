import pytest
from tasks.minibinder.repro.reports.assay_comparison import summary


def test_public_censored_measurements_are_not_exact_minima():
    rows=[]
    for i,kd in enumerate([dict(value=4,unit='nM',relation='eq'),dict(value=3.16,unit='nM',relation='lt'),
                          dict(value=.2,unit='uM',relation='eq'),dict(lower=50,upper=90,unit='nM',relation='interval')]):
        rows.append(dict(id=str(i),sequence=str(i),kind='minibinder.assay',state='SUCCEEDED',outcome='valid',
                         round=4,measurement=dict(kd=kd)))
    d=[dict(method='test',session='s',source='public',elapsed_s=1,records=rows)]
    row=summary(d)[0]['rounds'][3]
    assert row['confirmed_le100']==3
    assert row['exact']==2 and row['below_range']==1 and row['intervals']==1
    assert row['best_exact_nm']==4
    rows.append(rows[0])
    with pytest.raises(ValueError,match='duplicate'):summary(d)
