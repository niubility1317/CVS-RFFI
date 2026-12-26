import numpy as np
import pytest

from experiments.osr.transfer import paired, relations, Transfer
from experiments.osr.source_pairs import indices


def test_pair_geometry_and_genuine_impostor_balance():
    rng = np.random.default_rng(170)
    rx,d,y,_ = (a.ravel() for a in np.indices((2,3,6,6)))
    q,s,hit,cross = indices(rx,d,y,rng,2)
    assert np.all(d[q,None]!=d[s])
    assert np.array_equal(q[::2],q[1::2])
    assert np.all(rx[s[::2]]==rx[s[1::2]])
    assert np.all((y[q,None]==y[s])==hit[:,None])
    assert hit.mean()==cross.mean()==.5
    assert all(len(set(row))==5 for row in s)
    data = rng.normal(size=(8,21,32))
    bank = rng.normal(size=(8,5,21,32))
    ix = np.arange(8)
    np.testing.assert_allclose(paired(data,bank),relations(data,bank)[ix,ix],atol=1e-9)


def test_transfer_state_is_frozen_and_one_record_only(tmp_path):
    rng = np.random.default_rng(272)
    params = dict(mu=np.zeros(105),sd=np.ones(105),lin_w=rng.normal(size=(1,105)),lin_b=np.zeros(1))
    for i,m,n in [(0,105,64),(2,64,24),(4,24,1)]:
        params[f'w{i}']=rng.normal(size=(n,m))*.1
        params[f'b{i}']=np.zeros(n)
    x = rng.normal(size=(11,5,21,320))
    initial = Transfer.register(x[:6],params=params)
    with pytest.raises(ValueError):
        Transfer.register(x[6:],initial,params)
    model = Transfer.register(x[6:],initial)
    model.save(tmp_path/'model.npz')
    copy = Transfer.load(tmp_path/'model.npz')
    q = rng.normal(size=(8,21,320))
    a = model.scores(q)[0]
    assert copy.verify_one(q[3],2)['margin']==pytest.approx(a[3,-2])
    assert np.all(a[:,-2]<=a[:,1])
