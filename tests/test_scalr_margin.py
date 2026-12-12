import numpy as np
import pytest
from experiments.pamf_phase2_practical.milkr import scalr_margin as m
from experiments.pamf_phase2_practical import scalr_orbit_pilot as runner
from tests.test_scalr_incremental import data, take
from tests.test_scalr_orbit import unit


@pytest.mark.parametrize('relative', [True,False])
def test_gradient_and_retention_translation(relative):
    g = np.random.default_rng(101)
    X, prior, w = g.normal(size=(13,7)), g.normal(size=(13,11)), g.normal(size=77)
    y = g.integers(0,11,13)
    t = g.normal(size=(13,6))
    f = lambda a,b: m._objective(a,X,prior,y,.001,b,relative)
    val, grad = f(w,t)
    direction = g.normal(size=w.shape)
    numeric = (f(w+1e-6*direction,t)[0] - f(w-1e-6*direction,t)[0])/2e-6
    assert np.isclose(numeric, grad @ direction, rtol=1e-6, atol=1e-7)
    assert bool(np.isclose(val,f(w,t+g.normal(size=(13,1)))[0])) == relative


@pytest.mark.parametrize('k',[1,5])
def test_actual_iterative_training_chain_and_query_isolation(k):
    f,y,ids,rule = data(k)
    rng = np.random.default_rng(91)
    x = unit(rng.normal(size=(len(y),3,64)))
    p = f['teacher_probs']
    def step(a,b,prev=None):
        i = slice(a*k,b*k)
        return m.fit(take(f,i),x[i],p[i],y[i],ids[i],rule,prev)
    b = step(0,6)
    before = b.evaluate(None,x,p)['ce']
    first = step(6,8,b)
    second = step(8,10,first)
    np.testing.assert_array_equal(b.evaluate(None,x,p)['ce'],before)
    for arm,a in second.audit.items():
        assert a['iterations']>0 and a['objective_final'] < a['objective_start']
        assert a['teacher_columns']==(0 if arm=='ce' else 8)
        batch = second.evaluate(None,x,p)[arm]
        assert batch.shape==(len(y),10)
        np.testing.assert_allclose(batch[0],second.evaluate(None,x[:1],p[:1])[arm][0],atol=1e-9)
    assert not np.allclose(second.coefficients['retain_all'], second.coefficients['retain_relative'])
    with pytest.raises(ValueError,match='Repeated'):
        m.fit(take(f,y>=8), x[y>=8],p[y>=8],y[y>=8],ids[:2*k],rule,first)
    cfg=runner.read(runner.MARGIN)
    assert len(runner.expected(cfg,'1-1'))==20
