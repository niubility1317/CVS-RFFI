import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_plane as model, named_plane as old, six_response as six
from experiments.osr.device_predictive import resolve


def test_fixed_source_and_nomination():
    cfg=json.loads(Path('configs/osr_aligned_127.json').read_text())
    assert resolve(cfg) is model
    for key in ('aligned_run','classifier_ref','capsule'):
        with pytest.raises(ValueError):
            resolve(dict(cfg,**{key:'old'}))


def test_aligned_uses_same_physical_location(monkeypatch):
    rng=np.random.default_rng(82)
    iq=rng.normal(size=(2,2,256))
    x=rng.normal(size=(2,six.branch.WIDTH+3*six.WIDTH))
    def encoder(a,recovered):
        return None,None,x
    def base(a,b,split):
        split(a,False)
        split(b,True)
        return np.zeros((len(a),six.band.DEPTH,320))
    monkeypatch.setattr(six.band,'extract',base)
    z=model.extract(iq,iq,encoder)
    w=old.extract(iq,iq,encoder)
    for new,prev,block in zip(list(six.blocks(z))[1:],list(six.blocks(w))[1:],
                              (six.patch,six.anchor)):
        u=new[:,six.branch.DEPTH:].reshape(2,-1)
        v=prev[:,six.branch.DEPTH:].reshape(2,-1)
        assert np.array_equal(u[:,:block.WIDTH],u[:,block.WIDTH:2*block.WIDTH])
        assert np.array_equal(u[:,block.WIDTH:],v[:,block.WIDTH:])
        assert not np.allclose(u[:,:block.WIDTH],v[:,:block.WIDTH])


def test_mismatched_window_rejected_and_restored_state(tmp_path):
    rng=np.random.default_rng(83)
    x=rng.normal(size=(6,5,model.DEPTH,320)).astype('f')*.02
    for j,width in six.band.branch.w.VIEWS:
        x[:,:,j,width:]=0.
    state=model.Membership.register(list('abcdef'),list(range(30)),x,
           params=dict(table=rng.normal(size=(4,139))*.01),space=model.SPACE)
    f=tmp_path/'aligned.npz'
    state.save(f)
    with pytest.raises(ValueError):
        old.Membership.load(f)
    restored=model.Membership.load(f)
    assert np.allclose(state.verify_all(x[0,0],space=model.SPACE),
                       restored.verify_all(x[0,0],space=model.SPACE))
