from types import SimpleNamespace
import numpy as np
import pytest

from experiments.pamf_phase2_practical.milkr import scalr_complement as m
from experiments.pamf_phase2_practical import scalr_complement_pilot as worker
from tests.test_scalr_incremental import data, take
from tests.test_scalr_orbit import unit


def test_nullspace_blocks_both_source_paths_including_dependent_rows():
    rng = np.random.default_rng(33)
    a, b = rng.normal(size=(32,6)), rng.normal(size=(32,7))
    b[:,0] = a[:,0]
    obj = SimpleNamespace(parameters=[(np.zeros(32),None,a,None)]*8, neural=[[(b.T,) ]*8])
    spaces = m.bases(SimpleNamespace(encoders=[obj,obj]))
    _, q, v = spaces[0][0]
    assert q.shape[1] == 6 and v.shape[1] == 12
    x = rng.normal(size=(12,32))
    z = x - x@v@v.T
    np.testing.assert_allclose(z@a, 0, atol=1e-12)
    np.testing.assert_allclose(z@b, 0, atol=1e-12)
    assert np.linalg.norm((x-x@q@q.T)@b)>1


@pytest.mark.parametrize('k',[1,5])
def test_growth_reference_and_out_of_fold_fit(k):
    f,y,ids,rule=data(k)
    x = unit(np.random.default_rng(42).normal(size=(len(y),3,2,64)))
    def step(a,b,prev=None,anchor=None):
        i=slice(a*k,b*k)
        return m.fit(take(f,i),x[i],f['teacher_probs'][i],y[i],ids[i],rule,prev,anchor)
    b=step(0,6)
    c1=step(6,8,b,b)
    c2=step(8,10,c1,b)
    control=step(6,10,b,b)
    for L,full in zip(c2.heads.factors,control.heads.factors):
        np.testing.assert_allclose(L,full,atol=1e-11)
    all_scores=c2.evaluate(f,x,f['teacher_probs'])
    single=c2.evaluate(take(f,[5]),x[5:6],f['teacher_probs'][5:6])
    assert set(all_scores)==set(m.arms(k,4))
    for name,z in all_scores.items():
        assert z.shape==(len(y),10)
        np.testing.assert_allclose(z[5],single[name][0],atol=1e-9)
        if name not in m.CAL:
            np.testing.assert_allclose(z.sum(1),1,atol=1e-9)
    if k>1:
        assert c2.weights.sum()<=1+1e-12 and (c2.weights>=0).all()
        assert c2.risks[0].informative==(6*k,4*k)
        for new,ref in [('membership','reference'),('utility','reference'),('full','stack')]:
            for part in (slice(None,6),slice(6,None)):
                assert np.array_equal(all_scores[new][:,part].argmax(1),all_scores[ref][:,part].argmax(1))
    else:
        assert c2.weights is None and not c2.risks
    with pytest.raises(ValueError,match='Repeated'):
        m.fit(take(f,y>=8),x[y>=8],f['teacher_probs'][y>=8],y[y>=8],ids[:2*k],rule,c1,b)
    cfg=worker.read(worker.CONFIG)
    assert len(worker.suite.expected(cfg,'1-1'))==65


def test_unrecoverable_rows_do_not_induce_a_group_shift():
    y = np.repeat(np.arange(8),5)
    wrong = np.where(y<6,(y+1)%6,6+(y-5)%2)
    z = np.eye(8)[wrong]
    assert not m._winner_mask(z,y).any()
    fit=m._risk(z,y,5,True)
    np.testing.assert_allclose(fit.change(z),0.,atol=1e-13)
    assert fit.informative==(0,0)
