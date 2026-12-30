import numpy as np
import pytest
from experiments.osr import budget_retention as m


def test_incoming_unchanged_errors_reduce_trust():
    previous=np.array([[0,0],[0,1],[0,1],[1,1]])
    after=np.array([[0,0],[0,0],[0,2],[1,1]])
    y=np.array([0,0,2,1])
    w,total,right=m.reliability(previous,after,y,2)
    assert total[0,0]==3 and right[0,0]==2
    assert w[0,0]==pytest.approx(.25)
    assert w[1,0]==pytest.approx(.5)


def test_changed_nomination_cannot_inherit_a_margin():
    old=m.Policy(('a','b'),(),np.zeros((2,0)))
    new=m.Policy(('a','b','c'),(),np.ones((2,2)))
    p=np.array([0,1,1,0])
    current=np.array([0,0,2,0])
    m0=np.array([1.,1.,1.,-1.])
    z=np.array([-.25,-.1,-.5,.25])
    memory=m.advance(old,p,p,m0,m0,m0,None)
    out=m.advance(new,current,current,z,z,z,memory)[2]
    np.testing.assert_allclose(out[:,0],[.375,-.1,-.5,-.375])
    np.testing.assert_array_equal(out[:,m.ARMS.index('prior')],z)
    with pytest.raises(ValueError):
        m.advance(new,current,current,z,z,z,None)
