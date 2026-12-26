import numpy as np
import pytest
from experiments.osr import rival, response


def test_mined_negative_mass_and_density_correction():
    gap = np.array([[0.,.1,.1],[.02,.01,.5],[.6,.01,.08]])
    hit = np.eye(3,dtype=bool)
    law,uniform,closest,mined = rival.weights(gap,hit)
    for w in (uniform,closest,mined):
        assert w[hit].sum()==pytest.approx(.5)
        assert w[~hit].sum()==pytest.approx(.5)
    assert closest[0,1]==pytest.approx(1/12)
    assert closest[1,2]==0 and closest[2,0]==0
    assert (mined[~hit]*gap[~hit]).sum()<(uniform[~hit]*gap[~hit]).sum()
    # Recover the original discrete odds when evaluated at the source optimum.
    p = np.arange(1.,7.)
    corrected = np.log(p/mined[~hit])+np.log(rival.tilt(gap[~hit],law))
    np.testing.assert_allclose(corrected,np.log(p/uniform[~hit]))


def test_r14_control_and_independent_snapshot(tmp_path):
    rng=np.random.default_rng(3)
    def encoder(a):
        f = {k:a[:,0,:12] for k in ['z_id','fft','t_emb','f_emb','pa_local','sig_views']}
        return f,f
    wave=rng.normal(size=(44,2,256))
    f = rival.extract(wave,encoder)
    before = response.extract(wave,encoder)
    np.testing.assert_array_equal(f,before[:,np.r_[:37,53]])
    x = f[:30].reshape(6,5,38,320)
    q = f[30:]
    z,gaps = response.measurements(q,x)
    y=np.arange(len(q))%6
    params,diag=rival.fit_linear(z,y,gaps)
    old,other=response.fit_linear(response.measurements(before[30:],before[:30].reshape(6,5,54,320))[0],y)
    v,_=rival.predict(q,x,params)
    old_v,_=response.logits(before[30:],before[:30].reshape(6,5,54,320),old)
    np.testing.assert_allclose(v[0],old_v[2],atol=1e-8)
    np.testing.assert_allclose(v[4]-v[3],np.log(rival.tilt(gaps,params['law'])))
    first = rival.Rival.register(x[:3],params=params)
    latest = rival.Rival.register(x[3:],first)
    latest.save(tmp_path/'model.npz')
    loaded=rival.Rival.load(tmp_path/'model.npz')
    s,_=latest.scores(q)
    assert loaded.verify_one(q[2],1)['margin']==pytest.approx(s[2,-1])
    assert loaded.verify_one(q[2],1)['version']==rival.VERSION
    with pytest.raises(ValueError):
        response.Response.load(tmp_path/'model.npz')
