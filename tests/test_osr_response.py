import numpy as np
import pytest

from experiments.osr.response import (intervention, DELTA, extract, fit_linear, source_fit,
                                      Response, ARMS)
from experiments.osr.score import response_pairs


def test_correction_preserves_amplitude_and_direction():
    rng = np.random.default_rng(11)
    ref = rng.normal(size=20)+1j*rng.normal(size=20)
    theta = np.array([-.07,.08])
    t = np.arange(256)
    z = np.tile(ref,13)[None,:256]*np.exp(1j*t*theta[:,None]/20)
    recovered,zero,a,b = intervention(np.stack([z.real,z.imag],axis=1))
    np.testing.assert_allclose(recovered,theta,atol=1e-10)
    np.testing.assert_allclose(zero[0],zero[1],atol=1e-6)
    for iq,step in [(zero,0.),(a,DELTA),(b,-DELTA)]:
        w = iq[:,0]+1j*iq[:,1]
        np.testing.assert_allclose(abs(w),abs(z),rtol=1e-6)
        np.testing.assert_allclose(w[0],np.tile(ref,13)[:256]*np.exp(1j*t*step),atol=1e-6)


def test_view_isolation_and_no_query_pooling(tmp_path):
    rng = np.random.default_rng(172)
    def encoder(iq):
        f = {k:iq[:,0,:12] for k in ['z_id','fft','t_emb','f_emb','pa_local','sig_views']}
        return f,f
    raw = rng.normal(size=(35,2,256))
    x = extract(raw,encoder).reshape(7,5,54,320)
    q = extract(rng.normal(size=(10,2,256)),encoder)
    with pytest.raises(ValueError):
        source_fit(x,np.array([8]),None,None)
    model,diag = fit_linear(rng.normal(size=(180,6,147)),np.arange(180)%6)
    assert np.count_nonzero(model['table'][0,48:-1])==0
    assert np.count_nonzero(model['table'][1,:48])==0
    assert np.count_nonzero(model['table'][1,96:-1])==0
    assert all(r['end']<=r['start'] for r in diag.values())
    first = Response.register(x[:4],params=model)
    with pytest.raises(ValueError):
        Response.register(x[4:],first,model)
    state = Response.register(x[4:],first)
    state.save(tmp_path/'v.npz')
    s,_ = state.scores(q)
    np.testing.assert_array_less(s[:,5:]-1e-10,s[:,2:5])
    restored = Response.load(tmp_path/'v.npz')
    for j,arm in enumerate(ARMS):
        result = restored.verify_one(q[2],3,arm)
        assert result['margin']==pytest.approx(s[2,j],abs=1e-8)
        assert sum(result['proxy'].values())==pytest.approx(1.)


def test_frequency_rival_chosen_without_match_score(tmp_path):
    y = np.array([0,1,2,3])
    z = np.tile(np.array([[0.,.1,.2],[.1,0.,.5],[.2,.1,0.],[.2,.4,.5]]),(1,6))
    z[:,3:6]=[[1.,.7,1.2],[.6,.7,2.],[0.,1.,1.],[1.,2.,3.]]
    np.savez(tmp_path/'a.npz',ids=np.arange(4),evidence=z)
    out = response_pairs(tmp_path/'a.npz',np.arange(4),'raw',3,y,np.zeros(4),ARMS)
    assert out[0]['frequency_rival_win']==pytest.approx(2.5/3)
    assert out[0]['top_identity']==0.
    assert out[4]['count']==0 and out[4]['frequency_rival_win'] is None
