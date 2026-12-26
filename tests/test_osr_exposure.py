import numpy as np
import pytest
from experiments.osr.train_exposure import tasks,metadata_check
from experiments.osr.exposure import Exposure


def test_auxiliary_identity_not_exposed():
    metadata_check(['rx_i','day_i','domain'],'OE')
    with pytest.raises(ValueError):
        metadata_check(['rx_i','day_i','domain','y'],'OE')
    with pytest.raises(ValueError):
        metadata_check(['rx_i','day_i','domain'],'novel')


def test_only_probe_varies_for_impostor():
    rng=np.random.default_rng(81)
    rx,day,y,_ = (z.flatten() for z in np.indices((2,3,6,6)))
    x = rng.normal(size=(len(y),21,8))
    a,b,o = tasks(x,x,rx,day+1,y,rng,2)
    np.testing.assert_allclose(b,o)
    np.testing.assert_allclose(a[:,1:],b[:,:4])
    assert a.shape==(len(x)*2,5,105)


def test_identical_weights_give_equal_decisions(tmp_path):
    rng=np.random.default_rng(90)
    params=dict(mu=np.zeros(105),sd=np.ones(105))
    for i,m,n in [(0,105,64),(2,64,24),(4,24,1)]:
        w=rng.normal(size=(n,m))*.1
        for tag in ['control','exposed']:
            params[f'{tag}_w{i}']=w
            params[f'{tag}_b{i}']=np.zeros(n)
    x=rng.normal(size=(11,5,21,320))
    state=Exposure.register(x[:6],params=params)
    current=Exposure.register(x[6:],state)
    current.save(tmp_path/'f.npz')
    q=rng.normal(size=(3,21,320))
    s,_=Exposure.load(tmp_path/'f.npz').scores(q)
    np.testing.assert_allclose(s[:,0::2][:,:3],s[:,1::2][:,:3])
    assert current.verify_one(q[0],0)['margin']==pytest.approx(s[0,5])
