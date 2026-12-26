import numpy as np
import pytest
from scipy.special import expit

from experiments.osr import quality, fusion


def test_quality_uses_one_packet_and_is_gain_invariant():
    rng = np.random.default_rng(34)
    x,g = rng.normal(size=(2,9,2,256))
    a = quality.quality(x,g)
    np.testing.assert_allclose(a[4:5],quality.quality(3*x[4:5],.5*g[4:5]),atol=1e-10)
    assert np.isfinite(quality.quality(x,x)).all()


def test_switching_experts_learned_without_identity_input():
    rng = np.random.default_rng(456)
    true = np.eye(6,dtype=bool)[np.arange(120)%6]
    cov = rng.normal(size=(120,6,18))
    cov[:60,:,0] = -1
    cov[60:,:,0] = 1
    raw = np.where(true,3.,-3.)
    raw[60:] *= -1
    gate,diag = quality.fit_weights(raw,-raw,cov,true)
    assert diag['packet']['weighted_brier']<.01 and diag['fixed']['weighted_brier']>.20
    assert gate[1,0]>0 and np.all(gate[1,6:-1]==0)
    assert np.all(gate[0,:-1]==0)


def test_mixture_is_bounded_matches_references_and_replays(tmp_path):
    rng = np.random.default_rng(345)
    x = rng.normal(size=(8,5,43,320)).astype('f')
    q = rng.normal(size=(5,43,320)).astype('f')
    table = rng.normal(size=(5,142))*.04
    gate = rng.normal(size=(3,19))*.3
    gate[0] = 0
    gate[0,-1] = .4
    params = dict(table=table,gate=gate)
    raw,_ = fusion.logits(q,x,params)
    current,alpha = quality.logits(q,x,params)
    np.testing.assert_array_equal(current[:2],raw[[1,3]])
    np.testing.assert_allclose(expit(current[4]),(1-alpha)*expit(raw[0])+alpha*expit(raw[2]))
    state = quality.Quality.register(x[4:],quality.Quality.register(x[:4],params=params))
    state.save(tmp_path/'q.npz')
    model = quality.Quality.load(tmp_path/'q.npz')
    s,_ = model.scores(q)
    assert model.verify_one(q[1],0)['margin']==pytest.approx(s[1,-1])
    assert model.verify_one(q[1],0)['pair_dura_weight']==pytest.approx(alpha[1,0])
    with pytest.raises(ValueError):
        fusion.Fusion.load(tmp_path/'q.npz')


def test_unknown_changes_excludes_already_accepted_and_known():
    from experiments.osr.score import unknown_changes
    known = np.array([True,True,False,False,False,False,False])
    current = np.array([1,0,1,0,1,1,0],bool)
    previous = np.array([0,1,1,1,1,0,0],bool)
    assert unknown_changes(known,current,previous)==dict(prevented_unknown=1,added_unknown=1)
    assert unknown_changes(known,previous,previous)==dict(prevented_unknown=0,added_unknown=0)
    assert unknown_changes(known,current,np.zeros_like(current))==dict(prevented_unknown=0,added_unknown=3)
