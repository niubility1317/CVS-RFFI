from types import SimpleNamespace
import numpy as np
import pytest
from experiments.osr import budget_service as m


def test_proposed_name_is_never_replaced():
    system=SimpleNamespace(packed=SimpleNamespace(names=('a','b')))
    system.scores=lambda *args:(np.array([[.1,-1.,.9]]),np.array([[.6,.5,.7]]))
    iq=np.zeros((1,2,256))
    decision=m.Gate.verify_one(system,iq,None,None,None,None,'b','a')
    assert decision['accepted'] and decision['output']=='b'
    system.scores=lambda *args:(np.array([[-.1,1.,.9]]),np.array([[.6,.5,.7]]))
    rejected=m.Gate.verify_one(system,iq,None,None,None,None,'b','a')
    assert not rejected['accepted'] and rejected['output'] is None
    with pytest.raises(ValueError):
        m.Gate.verify_one(system,iq,None,None,None,None,'missing','a')
    with pytest.raises(ValueError):
        m.Gate.verify_one(system,np.repeat(iq,2,axis=0),None,None,None,None,'b','a')


def test_incompatible_device_list_or_advance_is_rejected():
    left=SimpleNamespace(registration=SimpleNamespace(names=('a',),ids=('one',)))
    right=SimpleNamespace(packed=SimpleNamespace(names=('a',),ids=('two',)))
    with pytest.raises(ValueError):
        m.System(None,None,left,right)
    with pytest.raises(ValueError):
        m.Enrollment.register_next(SimpleNamespace(stats=[None]*len(m.STAGES)))
    with pytest.raises(ValueError):
        m.load_system('not-read',12)
