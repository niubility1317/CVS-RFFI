import numpy as np
import pytest
from experiments.pamf_phase2_practical.milkr import scalr_gain as m
from experiments.pamf_phase2_practical import scalr_stability_pilot as runner
from tests.test_milkr_adaptive_residual import example,fixed
from tests.test_scalr_incremental import take


def test_dual_pair_reproduces_primal_and_sign():
    rng=np.random.default_rng(41)
    X=rng.normal(size=(20,11))
    q=rng.normal(size=(7,11))
    y=np.repeat(np.arange(4),5)
    model=m.pairs(X@X.T,y)
    a,b=np.full(7,3),np.full(7,1)
    A,B=X[y==3],X[y==1]
    delta=A.mean(0)-B.mean(0)
    residual=np.vstack((A-A.mean(0),B-B.mean(0)))
    scatter=residual.T@residual
    w=np.linalg.solve(scatter+np.eye(11)*scatter.trace()/8,delta)
    expected=2*(q-(A.mean(0)+B.mean(0))/2)@w/(delta@w)
    np.testing.assert_allclose(model.margin(q@X.T,a,b),expected,atol=1e-10)
    np.testing.assert_allclose(model.margin(q@X.T,b,a),-expected,atol=1e-10)
    with pytest.raises(ValueError,match='variance'):
        m.pairs(np.zeros((20,20)),y)


def test_neither_is_a_real_outcome_and_can_veto():
    x=np.zeros((8,2))
    y=np.array([0,1,2,3,6,7,8,9])
    left=np.zeros((8,6))
    right=np.zeros((8,4))
    model,counts=m.outcomes(x,y,left,right,5)
    assert counts==[1,1,6]
    prob=model.probabilities(x)
    assert (prob.argmax(1)==2).all()
    np.testing.assert_array_equal(m._credible(np.array([[.2,.3,.5],[.2,.5,.3],[.4,.4,.2]])),
                                  [False,True,False])


def test_incremental_gain_and_proposals():
    f=example(574,80)
    y=np.repeat(np.arange(16),5)
    ids=np.array([f'p{x}' for x in range(len(y))])
    def train(start,end,prev=None,anchor=None):
        i=slice(5*start,5*end)
        return m.fit(take(f,i),None,f['teacher_probs'][i],y[i],ids[i],dict(fixed(),ridge=.001),prev,anchor)
    b=train(0,6)
    q=example(79,121)
    before=b.evaluate(q,None,None)['B_R']
    c=train(6,11,b,b)
    state=train(11,16,c,b)
    result=state.evaluate(q,None,None)
    assert set(result)==set(m.arms(5,10))
    one=state.evaluate(take(q,[6]),None,None)
    for name,z in result.items():
        np.testing.assert_allclose(one[name][0],z[6],atol=1e-9)
    def old(name):
        return result[name].argmax(1)<6
    for name in ['old_rank','new_rank','both_rank','hard_rank']:
        np.testing.assert_array_equal(old(name),old('stage_veto'))
    np.testing.assert_array_equal(old('switch_rank'),old('r11'))
    for name in ['full','expect','credible','vote','pair_veto','margin_gain']:
        assert np.all(old('r11')<=old(name)) and np.all(old(name)<=old('stage_veto'))
    stable=old('full')==old('stage_veto')
    np.testing.assert_array_equal(result['full'][stable].argmax(1),result['stage_veto'][stable].argmax(1))
    np.testing.assert_array_equal(b.evaluate(q,None,None)['B_R'],before)
    ids[55]=ids[0]
    with pytest.raises(ValueError,match='Repeated'):
        train(11,16,c,b)


def test_all_units_before_scoring(tmp_path):
    cfg=runner.read(runner.GAIN)
    jobs=[runner.suite.expected(runner.local(cfg,p),rx) for p,rx in runner.units(cfg)]
    assert cfg['input_path']=='S0Q0' and len(jobs)==9 and len(set.union(*jobs))==441
    with pytest.raises(FileNotFoundError):
        runner.verify(cfg,tmp_path)
    with pytest.raises(ValueError,match='five'):
        m.arms(1,5)
