import numpy as np
import pytest

from experiments.pamf_phase2_practical.milkr import scalr_stability as m
from experiments.pamf_phase2_practical import scalr_stability_pilot as runner
from tests.test_scalr_incremental import data, take
from tests.test_milkr_adaptive_residual import fixed, example


def test_class_jackknife_and_member_calibration_symmetry():
    rng = np.random.default_rng(456)
    y = np.repeat(np.arange(11), 5)
    z = rng.normal(size=(len(y), 11)) + np.eye(11)[y]
    rule = m.boundary(z, y, 5, local=True)
    remap = np.r_[rng.permutation(6), 6+rng.permutation(5)]
    permuted = z[:, np.argsort(remap)]
    other = m.boundary(permuted, remap[y], 5, local=True)
    assert 0 <= rule.stability <= 1 and rule.variance > 0
    np.testing.assert_allclose(rule.shift(z),other.shift(permuted),atol=1e-7)
    assert np.linalg.norm(rule.shift(z)) <= np.linalg.norm(rule.shift(z,shrink=False))
    with pytest.raises(ValueError, match='Two complete'):
        m.boundary(z[:-5], y[:-5], 5)
    assert m._retention(z,z,y)==0


@pytest.mark.parametrize('k',[1,5])
def test_session_isolation_and_matched_competition(k):
    x = example(458, 16*k)
    y = np.repeat(np.arange(16),k)
    ids = np.array([f'id{i}' for i in range(len(y))])
    def fit(a,b,prev=None,anchor=None):
        i = slice(k*a,k*b)
        return m.fit(take(x,i),x['z_id'][i],x['teacher_probs'][i],y[i],ids[i],
                     dict(fixed(),ridge=.001),prev,anchor)
    b = fit(0,6)
    first = fit(6,11,b,b)
    q = example(462,14)
    def read(state,features):
        return state.evaluate(features,features['z_id'],features['teacher_probs'])
    before = read(first,q)
    second = fit(11,16,first,b)
    full = read(second,q)
    assert set(full)==set(m.arms(k,10))
    assert np.array_equal(read(first,q)['reference'],before['reference'])
    np.testing.assert_allclose(full['reference'],second.source.evaluate(q)[0][0],atol=2e-10)
    single=read(second,take(q,[3]))
    for name,values in full.items():
        np.testing.assert_allclose(single[name][0],values[3],atol=1e-10)
    if k==5:
        for name,ref in [('memory','reference'),('session','reference'),('full','local_stable')]:
            np.testing.assert_array_equal(full[name].argmax(1)<6,full[ref].argmax(1)<6)
        for name in ('membership','utility','stable','local','local_stable','harmonic'):
            for s in (slice(0,6),slice(6,None)):
                np.testing.assert_array_equal(full[name][:,s].argmax(1),full['reference'][:,s].argmax(1))
        for s in (slice(0,6),slice(6,11),slice(11,None)):
            np.testing.assert_allclose(full['memory'][:,s].max(1),full['reference'][:,s].max(1))
    else:
        assert not second.audit['query_fit']
        assert min(.5,second.audit['beta'])<=second.audit['stable_beta']<=max(.5,second.audit['beta'])
    with pytest.raises(ValueError,match='Repeated'):
        m.fit(take(x,slice(11*k,None)),None,x['teacher_probs'][11*k:],y[11*k:],ids[:5*k],fixed(),first,b)


def test_one_shot_deletion_recomputes_the_gate():
    f,y,ids,rule = data(1)
    b = m.ridge.fit_B(take(f,y<6),y[:6],ids[:6],fixed=rule)
    s = b.append(take(f,y>=6),y[6:],ids[6:])
    beta, stable, local, variance, t = m.prior_weights(s)
    assert np.isclose(beta,m._prior_params(m.one.dual(s.experts[0].factor)[0],y,f['teacher_probs'])[0])
    L=s.experts[0].factor
    A=L@L.T
    deleted=[]
    for i in range(10):
        j=np.arange(10)!=i
        Q=m.one.dual(np.linalg.cholesky(A[j][:,j]))[0]
        deleted.append(m._prior_params(Q,y[j],f['teacher_probs'][j])[0])
    assert np.isclose(variance,9*np.var(deleted))
    assert 0<=t<=1 and 0<=stable<=1 and (local>=0).all() and (local<=1).all()


def test_pool_matrix_and_score_barrier(tmp_path):
    cfg=runner.read(runner.CONFIG)
    assert len(runner.units(cfg))==9
    jobs=[runner.suite.expected(runner.local(cfg,pool),rx) for pool,rx in runner.units(cfg)]
    assert {len(j) for j in jobs}=={48}
    assert len(set.union(*jobs))==9*48
    with pytest.raises(FileNotFoundError):
        runner.verify(cfg,tmp_path)
