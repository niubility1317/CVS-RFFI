import pytest
import numpy as np
from experiments.osr.budget_temporal import STAGES,Snapshot,metrics,ARMS


def test_register_before_using_current_name(tmp_path):
    a=Snapshot((),(),()).extend(range(6),range(120))
    with pytest.raises(ValueError):
        a.extend([6,7],range(119,159))
    x=a.extend([6,7],range(120,160))
    file=tmp_path/'bank.npz'
    x.save(file)
    with pytest.raises(ValueError):
        x.load(file,a.names,a.ids)
    assert x.load(file,x.names,x.ids)==x


def test_integral_has_no_prebirth_contribution_or_cross_probe_dependence():
    rows=[np.full((2,n,4),i+1.) for i,n in enumerate(STAGES[:3])]
    p=np.array([6,9])
    output,t=metrics(rows,p,STAGES[:3])
    assert np.allclose(t[:,0],(2+6+3)/6)
    assert np.allclose(t[:,6],(6+3)/4)
    assert np.all(t[:,8:]==3)
    assert np.array_equal(output[:,ARMS.index('static')],np.full(2,3.))
    assert np.allclose(output[:1],metrics([x[:1] for x in rows],p[:1],STAGES[:3])[0])
    with pytest.raises(ValueError):
        metrics(rows,p,STAGES[:2])
    with pytest.raises(ValueError):
        metrics(rows[:-1],p,STAGES[:2])
