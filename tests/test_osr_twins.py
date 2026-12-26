import numpy as np
import pytest
import torch

from experiments.osr import twins as m,window


def test_parities_do_not_share_samples():
    rng = np.random.default_rng(27)
    x = rng.normal(size=(3,2,256))
    y = x.copy()
    for s in (1,3,5,7):
        y[:,:,20*s:20*s+20] = rng.normal(size=(3,2,20))
    a,b = m.views(x),m.views(y)
    np.testing.assert_array_equal(a[:,1],b[:,1])
    assert np.max(abs(a[:,0]-b[:,0]))>1
    np.testing.assert_allclose(m.views(np.stack((-x[:,1],x[:,0]),1)*2.),a,atol=1e-6)
    with pytest.raises(ValueError):
        m.views(np.zeros_like(x))


def test_no_tx_or_held_receiver_and_balanced_exposure():
    rx = np.repeat([1,3,4,6],432)
    day = np.tile(np.repeat([1,2,3],144),4)
    seen = np.zeros((2,3456),int)
    for i,j,b in m.schedule(rx,day,9,4):
        assert len(set(i))==len(set(j))==144 and (i<1728).all()
        assert (j>=1728).sum()==72
        assert set(b)=={0,1}
        np.testing.assert_array_equal(rx[i],rx[j%1728])
        np.testing.assert_array_equal(day[i],day[j%1728])
        seen[0,i]+=1
        seen[1,j]+=1
    assert (seen[0,:1728]==4).all() and not seen[0,1728:].any()
    assert (seen[1]==2).all()
    rx[0]=8
    with pytest.raises(ValueError):
        next(m.schedule(rx,day,9,4))


def test_cpu_fit_and_embedding_independence(tmp_path,monkeypatch):
    monkeypatch.setenv('TORCHINDUCTOR_CACHE_DIR',str(tmp_path/'cache'))
    torch.set_num_threads(1)
    rng = np.random.default_rng(80)
    x = rng.normal(size=(4,1728,2,256)).astype('f')
    rx = np.repeat([1,3,4,6],432)
    day = np.tile(np.repeat([1,2,3],144),4)
    run = m.train(x[:2],x[2:],rx,day,9,2,tmp_path,'cpu')
    assert run['exposure']==[[3456,0],[1728,1728]]
    extract = m.Extract(tmp_path,'cpu')
    a = extract.representations(x[0,:4],x[1,:4])
    b = extract.representations(x[0,2:3],x[1,2:3])
    assert a.shape==(4,10,48)
    np.testing.assert_allclose(a[2],b[0],atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(a,axis=-1),1.,atol=1e-5)


def test_registration_reload_and_frozen_feature_boundary(tmp_path):
    rng = np.random.default_rng(123)
    weights = rng.normal(size=(4,169))*.0002
    f = rng.normal(size=(11,5,65,320)).astype('f')
    a = m.Membership.register(list(range(6)),list(range(30)),f[:6],params=dict(table=weights),space=m.SPACE)
    b = m.Membership.register(list(range(6,11)),list(range(30,55)),f[6:],previous=a,space=m.SPACE)
    b.save(tmp_path/'state.npz')
    loaded = m.Membership.load(tmp_path/'state.npz')
    q = f[0,0]
    assert loaded.verify_one(q,space=m.SPACE)==b.verify_one(q,space=m.SPACE)
    with pytest.raises(ValueError):
        window.Membership.load(tmp_path/'state.npz')
