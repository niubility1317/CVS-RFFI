import numpy as np
import pytest
from experiments.osr import cycles as m, frame_margin


@pytest.mark.parametrize('n,p,b,off', [(256,20,7,64),(8192,1024,8,0)])
def test_repeated_interval(n,p,b,off):
    rng = np.random.default_rng(204)
    base = rng.normal(size=(3,p))+1j*rng.normal(size=(3,p))
    omega = np.array([2.8,0.,-2.7])
    def packet(x):
        a = np.zeros((3,n),complex)
        a[:,off:off+b*p] = np.tile(x,(1,b))*np.exp(1j*omega[:,None]*np.arange(b*p)/p)
        return a
    x = packet(base)
    z = m.feature(x)
    np.testing.assert_allclose(z[:,0,:2],np.c_[np.cos(omega),np.sin(omega)],atol=1e-6)
    np.testing.assert_allclose(z,m.feature(packet(np.roll(base,3,axis=1))*(2+4j)),atol=1e-6)
    np.testing.assert_array_equal(z[:1],m.feature(x[:1]))
    delta = ((z[0]-z[1])**2).sum(1)
    np.testing.assert_allclose(delta[2],delta[:2].mean(),rtol=1e-6)
    with pytest.raises(ValueError):
        m.feature(x*0)


def test_incremental_version_separation(tmp_path):
    rng = np.random.default_rng(204)
    x = rng.normal(size=(4,5,256))+1j*rng.normal(size=(4,5,256))
    model = m.register(['a','b'],range(10),x[:2])
    state = m.register(['c','d'],range(10,20),x[2:],model)
    file = tmp_path/'new.npz'
    state.save(file)
    assert m.State.load(file).verify_one(x[0,0])==state.verify_one(x[0,0])
    with pytest.raises(ValueError):
        frame_margin.State.load(file)
    with pytest.raises(ValueError):
        frame_margin.register(['c','d'],range(10,20),x[2:],model)
    with pytest.raises(ValueError):
        state.verify_one(np.ones(8192,complex))


def test_score_all_arms_across_dates(tmp_path):
    import json
    from experiments.osr import waveform_source as run
    rng = np.random.default_rng(46)
    cfg = dict(feature='cycles', control='prior', devices={'wisig': dict(
        length=256, count=3, r=[1], stages=[2], capsule='example')})
    root = tmp_path/'today'
    current = root/'wisig/1'
    prior = tmp_path/'prior/wisig/1'
    for folder in (current,prior):
        folder.mkdir(parents=True)
    y = np.repeat([0,1,2],40)
    ids = np.arange(len(y))
    for folder in (current,prior):
        run.save(folder/'private.npz', ids=ids, y=y, day=ids%2,
                 physical=ids+100, order=np.arange(3))
    run.save(prior/'pred-1-2.npz', names=[0,1], ids=ids, arms=['centered_balanced'],
             scores=np.ones((120,1)))
    x = rng.normal(size=(130,256))+1j*rng.normal(size=(130,256))
    run.save(current/'batch-2.npz',ids=np.arange(10),names=[0,1],split='example-1-2',
             iq=x[:10].reshape(2,5,256))
    run.save(current/'probe.npz',ids=ids,iq=x[10:],capsule='example')
    run.predict(root,cfg)
    run.score(root,cfg)
    rows = json.loads((root/'metrics.json').read_text('utf8'))
    assert len(rows)==12
    for r in rows:
        assert 0<=r['gallery_win']<=r['single_win']<=1
        assert r['unknown_saved']==round(40*r['R'])
        assert r['known_lost']==round(80*(1-r['C']))
