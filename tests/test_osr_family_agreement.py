import numpy as np
import pytest
from scipy.special import softmax

from experiments.osr import family_agreement as g
from experiments.osr import registration_wccn as w
from experiments.osr.score import methods


def test_consensus_identity_and_excluded_device():
    rng = np.random.default_rng(53)
    signals = rng.normal(size=(4,9,11))
    raw, base, a,b = signals
    peak, soft = g.adjust(signals)
    expected = np.log(11*(softmax(a,1)*softmax(b,1)).sum(1))
    np.testing.assert_allclose(soft,base+expected[:,None],atol=1e-12)
    assert np.all(peak<=base+1e-12)
    shifted=signals.copy()
    shifted[2:] += np.array([12.,-7.])[:,None,None]
    np.testing.assert_allclose(g.adjust(shifted),g.adjust(signals),atol=1e-12)
    shifted[:, :, 3]=-np.inf
    keep=np.arange(11)!=3
    np.testing.assert_allclose(g.adjust(shifted)[:,:,keep],g.adjust(signals[:,:,keep]),atol=1e-12)
    signals[2]=0.
    np.testing.assert_allclose(g.adjust(signals)[1],base,atol=1e-12)


def test_past_decision_uses_only_past_competitors():
    raw = np.zeros((4,1,3))
    raw[1,0]=[0.,0.,-1.]
    raw[2,0,2]=50.
    raw[3,0,2]=-50.
    cuts=np.zeros((2,3,11))
    cuts[0,1,0]=-.5
    cuts[1,1,0]=-100.
    cuts[1,2,5]=1.
    for mode in (0,1):
        current,active,_ = g.replay(raw,mode,[2,3],cuts)
        assert current[0]>0 and active[0]==pytest.approx(.5)
        assert g.adjust(raw)[mode,0,0]<-.5


def test_full_matcher_decomposition_and_single_query(tmp_path):
    rng = np.random.default_rng(53)
    x = rng.normal(size=(9,5,55,320)).astype('f')*.015
    for j,d in w.VIEWS:
        x[:,:,j,d:]=0.
    names,ids=tuple('abcdefghi'),tuple(map(str,range(45)))
    params=dict(table=rng.normal(size=(4,139))*.02)
    table=params['table']
    state=control=None
    start=0
    for n in [6,8,9]:
        def extend(cls,previous):
            return cls.register(names[start:n],ids[5*start:5*n],x[start:n],space=g.SPACE,
                                previous=previous,params=None if start else params)
        state=extend(g.Membership,state)
        control=extend(w.Membership,control)
        q = x[[0,1,5],0]
        raw = g.observe(q,x[:n],table,state.gate.means)
        np.testing.assert_allclose(raw[0],raw[2]+raw[3]+table[0,-1],atol=1e-10)
        expected = control.scores(q,space=g.SPACE)[0]
        scores = state.scores(q,space=g.SPACE)[0]
        np.testing.assert_allclose(scores[:,:4],expected[:,:4],atol=1e-10)
        if start:
            for mode in [0,1]:
                past = g.replay(raw[:,:,:start],mode,state.gate.counts[:-1],
                                state.gate.cuts[:-1,mode+2])[1]
                np.testing.assert_allclose(past,earlier[:,5+2*mode],atol=1e-10)
        earlier=scores
        start=n
    state.save(tmp_path/'state.npz')
    restored=g.Membership.load(tmp_path/'state.npz')
    assert methods({'verifier':'family_agreement'})==(g.ARMS,g.PRIMARY)
    assert restored.verify_one(q[0],space=g.SPACE)['margin']==pytest.approx(earlier[0,7])
    assert (restored.gate.audit[:,:,3]<=restored.gate.audit[:,:,2]).all()
    with pytest.raises(ValueError):
        restored.verify_one(q[0],space='other')
