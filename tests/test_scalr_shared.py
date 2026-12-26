import numpy as np
import pytest

from experiments.pamf_phase2_practical.milkr.scalr_shared import Head, coordinates, domain, predict_one, protect
from experiments.pamf_phase2_practical.scalr_shared_score import transitions


def sample(k=5):
    rng = np.random.default_rng(318)
    y = np.repeat(np.arange(11), k)
    x = rng.normal(size=(len(y),8,64)) * np.geomspace(1, .02, 64)
    x /= np.linalg.norm(x,axis=-1,keepdims=True)
    p = rng.dirichlet(np.ones(6), size=len(y))
    return x, p, y, np.array([f'obs{j}' for j in range(len(y))])


def test_held_identity_exclusion_and_one_shot():
    x, _, y, _ = sample()
    other = x.copy()
    other[(y<6)&(y%2==0)] *= 10
    for mode, df in [('old0',12), ('joint0',32)]:
        w, actual, _ = domain(x,y,mode)
        assert actual == df
        np.testing.assert_array_equal(w, domain(other,y,mode)[0])
    changed = x.copy()
    changed[y>=6] *= 4
    assert np.array_equal(domain(x,y,'old')[0], domain(changed,y,'old')[0])
    assert not np.allclose(domain(x,y,'joint')[0], domain(changed,y,'joint')[0])
    x, _, y, _ = sample(1)
    assert domain(x,y,'joint')[1] == 0


@pytest.mark.parametrize('mode', ['identity','old','joint','coral'])
def test_chain_and_disjointness(mode, tmp_path):
    x,p,y,ids = sample()
    names = tuple(f'tx{j}' for j in range(11))
    b = Head.register(mode,names[:6],x[:30],p[:30],y[:30],ids[:30],'S0Q0','b')
    before = b.predict(x[:2],p[:2])[0]
    args = [mode,names,x[30:],p[30:],y[30:],ids[30:],'S0Q0','c',b]
    c = Head.register(*args)
    assert c.verify_block()[0] < 1e-8
    assert np.array_equal(before,b.predict(x[:2],p[:2])[0])
    assert np.allclose(c.transform,domain(x,y,mode)[0])
    c.save(tmp_path/'head.npz')
    loaded = Head.load(tmp_path/'head.npz')
    assert np.allclose(c.predict(x[:3],p[:3])[0],loaded.predict(x[:3],p[:3])[0])
    with pytest.raises(FileExistsError):
        c.save(tmp_path/'head.npz')
    for i,value in ((5,ids[:25]),(6,'S1Q1'),(7,'b'),(1,names[::-1]),(4,y[30:]-1)):
        bad = args.copy()
        bad[i] = value
        with pytest.raises(ValueError):
            Head.register(*bad)
    f = {'teacher_probs':p[:1]}
    for j, key in enumerate(('C4_','')):
        f[key+'sig_views'] = np.pad(x[:1,j*4:j*4+3],((0,0),(0,0),(0,48))).reshape(1,-1)
        f[key+'z_id'] = x[:1,j*4+3]
    np.testing.assert_allclose(coordinates(f),x[:1])
    known = predict_one([b,loaded], f)
    expected = protect(c.predict(x[:2],p[:2])[0],before)
    np.testing.assert_allclose(known['scores'],expected[0],atol=1e-9)
    assert known['classes']==names and known['local_distances'].shape==(11,)


def test_transition_counts():
    y = np.array([0,1,2,0,1,2])
    prev = np.array([0,1,2,1,0,2])
    pred = np.array([0,8,1,0,2,2])
    stats = transitions(y,pred,prev,y<6,6)
    assert stats == dict(previous_correct=4, kept=2, to_batch=1, other_loss=1, recovered=1, retention=50.)
