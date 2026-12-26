import numpy as np
import pytest
from experiments.osr import response,fusion
from experiments.osr.score import verify_predictions
from experiments.pamf_phase2_practical.io import write


def test_single_path_reproduction_and_shift_coordinates(tmp_path):
    rng = np.random.default_rng(916)
    def encoder(a,restored=False):
        f = {k:a[:,0,:12] for k in ['z_id','fft','t_emb','f_emb','pa_local','sig_views']}
        return {k:v*(1.-2*restored) for k,v in f.items()},f
    a,b = rng.normal(size=(2,60,2,256))
    with pytest.raises(ValueError):
        fusion.extract(a,b[:50],encoder)
    # Mapped coordinates may change between views and must stay out of the native delta.
    empty = fusion.extract(a,a,encoder)
    np.testing.assert_array_equal(fusion.direction(empty),0.)
    f = fusion.extract(a,b,encoder)
    x = f[:30].reshape(6,5,43,320)
    z,_ = fusion.measurements(f[30:],x)
    y = np.arange(30)%6
    params,diag = fusion.fit(z,y)
    scores,_ = fusion.logits(f[30:],x,params)
    for j,iq in enumerate((a,b)):
        old = response.extract(iq,lambda v:encoder(v,bool(j)))
        bank = old[:30].reshape(6,5,54,320)
        u,_ = response.measurements(old[30:],bank)
        w,_ = response.fit_linear(u,y)
        original,_ = response.logits(old[30:],bank,w)
        np.testing.assert_allclose(original[2],scores[2*j],atol=1e-8)
    np.testing.assert_allclose(scores[1],(scores[0]+scores[2])/2,atol=1e-9)
    first = fusion.Fusion.register(x[:3],params=params)
    model = fusion.Fusion.register(x[3:],first)
    model.save(tmp_path/'model.npz')
    copy = fusion.Fusion.load(tmp_path/'model.npz')
    assert copy.verify_one(f[31],3)['margin']==pytest.approx(model.scores(f[30:])[0][1,-1])
    assert copy.verify_one(f[31],3)['margin']==copy.verify_one(f[31],2)['margin']


def test_distinct_candidates_must_have_identical_gate(tmp_path):
    cfg = dict(verifier='fusion',paths=['raw','dura'],seed=1,stages=[6],splits=['a'])
    for j,path in enumerate(cfg['paths']):
        folder = tmp_path/path
        folder.mkdir()
        write(folder/'complete.json',dict(path=path,model_seed=1,truth_read=False,query_fit=False,
                                           records=[dict(split='a')]))
        p = np.array([j,j+1])
        np.savez(folder/'pred-6.npz',ids=[3,4],arms=fusion.ARMS,split='a',logits=np.eye(6)[p],
                 score=np.zeros((2,8))+j,y=p)
    with pytest.raises((ValueError,RuntimeError),match='Shared gate'):
        verify_predictions(tmp_path,cfg)
