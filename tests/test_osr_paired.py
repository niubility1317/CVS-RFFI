import numpy as np
import pytest
from scipy.optimize import check_grad
from scipy.special import logsumexp

from experiments.osr.paired import Paired, objective, train
from experiments.osr.score import triage, weights, ranking


@pytest.mark.parametrize("omit",[False,True])
def test_analytic_gradient_and_literal_deletion(omit):
    rng = np.random.default_rng(61)
    x = rng.normal(size=(8,4,6))
    theta = rng.normal(size=7)
    y = np.arange(8)%4
    def literal(t):
        losses = []
        for z,i in zip(x,y):
            h = z@t[:-1]+t[-1]
            v = [np.log(np.exp(np.delete(h,j)).mean()) for j in range(4)] if omit else h
            sign = 1 if omit else -1
            pos = np.logaddexp(0,sign*v[i])
            neg = np.logaddexp(0,-sign*np.delete(v,i)).mean()
            losses.append(.5*(pos+neg)+.2*(logsumexp(h)-h[i]))
        return np.mean(losses)+.05*np.sum(t[:-1]**2)
    assert literal(theta)==pytest.approx(objective(theta,x,y,omit)[0])
    assert check_grad(literal,lambda t:objective(t,x,y,omit)[1],theta)<2e-6
    ix = [1,0,3,2]
    np.testing.assert_allclose(train(x),train(x.reshape(2,4,4,6)[:,ix][:,:,ix].reshape(x.shape)),atol=1e-8)


def test_snapshot_replay_and_no_query_pooling(tmp_path):
    rng = np.random.default_rng(182)
    params = dict(r05_lin_w=rng.normal(size=(1,105)),r05_lin_b=np.zeros(1))
    for key in ['r05_','r08_']:
        params[key+'mu'] = np.zeros(105)
        params[key+'sd'] = np.ones(105)
    for tag in ['r05_','r08_control_','r08_exposed_']:
        for i,m,n in [(0,105,8),(2,8,8),(4,8,1)]:
            params[f'{tag}w{i}'] = .1*rng.normal(size=(n,m))
            params[f'{tag}b{i}'] = np.zeros(n)
    x = rng.normal(size=(8,5,21,320))
    first = Paired.register(x[:5],params=params)
    with pytest.raises(ValueError):
        Paired.register(x[5:],first,params)
    with pytest.raises(ValueError):
        Paired.register(x[:5,:4],params=params)
    second = Paired.register(x[5:],first)
    second.save(tmp_path/'model.npz')
    state = Paired.load(tmp_path/'model.npz')
    np.testing.assert_array_equal(first.tables[0],state.tables[0])
    q = rng.normal(size=(5,21,320))
    a,_ = second.scores(q)
    b = state.verify_one(q[2],4)
    assert b['margin']==pytest.approx(a[2,6])
    assert sum(b['omission_proxy'].values())==pytest.approx(1.)
    with pytest.raises(ValueError):
        state.verify_one(q[0],8)
    assert np.all(a[:,6]<=a[:,2])
    assert np.all(a[:,7]>=first.scores(q)[0][:,6]-1e-8)


def test_macro_auc_decomposition_unequal_counts():
    y = np.array([0,1,1,1,2,2,3])
    p = np.array([0,0,1,0,0,1,1])
    s = np.array([2,1,0,-2,0,1,2])
    t = triage(y,2,p,s)
    assert t['B']==pytest.approx(2/3)
    assert t['hit_necessary_auc']==pytest.approx(.9*(1-.02/(2/3)))
    assert t['miss_necessary_auc']==pytest.approx(.9*.7)
    r = ranking(s,weights(y,y<2),weights(y,y>=2),p==y)
    assert r['auc']==pytest.approx(t['B']*t['hit_auc']+(1-t['B'])*t['miss_auc'])
    assert triage(y,2,y,s)['miss_auc'] is None
