import numpy as np
import pytest

from experiments.osr.tails import Tail,tail_fit,rank
from experiments.osr.preamble import Preamble


def test_no_genuine_in_impostor_fit():
    r = np.random.default_rng(221)
    x = r.normal(size=(44,11))
    before = tail_fit(x)
    x[np.arange(44),np.arange(44)%11] = 1e7
    np.testing.assert_array_equal(before,tail_fit(x))
    # A six-device split cannot have a lower known rank than 1/7.
    assert rank(np.zeros(6),-1.)==pytest.approx(1/7)
    assert rank(np.zeros(6),0.)==1.


def test_order_replay_and_control(tmp_path):
    rng = np.random.default_rng(22)
    params=dict(mu=np.zeros(105),sd=np.ones(105),coeff=rng.normal(size=(6,12)))
    params['coeff'][4,3:9]=0.
    for tag in ['exposed_','control_']:
        for i,m,n in [(0,105,10),(2,10,6),(4,6,1)]:
            params[f'{tag}w{i}']=.1*rng.normal(size=(n,m))
            params[f'{tag}b{i}']=np.zeros(n)
    x = rng.normal(size=(11,5,23,320))
    q = rng.normal(size=(12,23,320))
    initial = Tail.register(x[:6],params=params)
    assert np.all(initial.scores(q)[0][:,7]>0)
    with pytest.raises(ValueError):
        Tail.register(x[6:],initial,params)
    current = Tail.register(x[6:],initial)
    current.save(tmp_path/'f.npz')
    m = Tail.load(tmp_path/'f.npz')
    s,_ = m.scores(q)
    rev = Tail.register(x[rng.permutation(11)],params=params)
    np.testing.assert_allclose(s,rev.scores(q)[0],atol=1e-9)
    prior = Preamble.register(x,params=params)
    np.testing.assert_allclose(s[:,0],prior.scores(q)[0][:,4],atol=1e-9)
    assert m.verify_one(q[2],10)['margin']==pytest.approx(s[2,4])
    assert initial.x.shape[0]==6
    with pytest.raises(ValueError):
        m.verify_one(q[0],11)
