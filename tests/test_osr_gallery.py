import numpy as np
import pytest

from experiments.osr.gallery import Gallery,Library,views
from experiments.osr.gallery_predict import candidate


def test_enrollment_is_exclusive_and_permutation_equivariant(tmp_path):
    rng = np.random.default_rng(61)
    x = rng.normal(size=(11,5,16,22))
    q = rng.normal(size=(9,16,22))
    g = Gallery.register(x[:6])
    h = Gallery.register(x[6:],g)
    g.save(tmp_path/'gallery.npz')
    assert g.anchor==h.anchor and g.x.shape[0]==6 and h.x.shape[0]==11
    assert np.isfinite(h.scores(q)[0]).all()
    p = Gallery.register(x[:6][::-1])
    np.testing.assert_allclose(g.scores(q)[0],p.scores(q)[0],rtol=1e-6,atol=1e-8)
    h = Gallery.load(tmp_path/'gallery.npz')
    np.testing.assert_allclose(h.scores(q)[0][0,-1],g.verify_one(q[0],0)['margin'])
    with pytest.raises(ValueError):
        g.verify_one(q[0],6)


def test_prior_id_and_split_are_not_interchangeable(tmp_path):
    p = tmp_path/'p.npz'
    np.savez(p,split='one',ids=['a','b'],y=[0,1],logits=np.eye(2),nearest=np.zeros(2))
    candidate(p,['a','b'],'one',2)
    with pytest.raises(ValueError):
        candidate(p,['b','a'],'one',2)
    with pytest.raises(ValueError):
        candidate(p,['a','b'],'two',2)


def test_identity_shift_is_measurable():
    rng = np.random.default_rng(89)
    centers = rng.normal(size=(10,16,12))
    x = centers[:6,None]+rng.normal(size=(6,5,16,12))*.22
    q = centers+rng.normal(size=centers.shape)*.22
    g = Gallery.register(x)
    s,_ = g.scores(q)
    assert np.min(s[:6,0])>np.max(s[6:,0])
    assert np.min(s[:6,-1])>np.max(s[6:,-1])
