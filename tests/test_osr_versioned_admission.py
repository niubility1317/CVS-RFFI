import numpy as np
import pytest

from experiments.osr import versioned_admission as v
from experiments.osr import registration_wccn as w


def test_prior_rejection_requires_new_win_and_gate():
    # Rows: refit only, witnessed, insufficient entry odds, withdrawn, kept, no anchor win.
    previous = np.repeat(np.array([-1., -1., -1., 1., 1., -1.])[:,None],2,axis=1)
    current = np.array([1., 1., 1., -1., 1., 1.])
    h = np.array([[3.,2.],[-2.,3.],[-3.,-1.],[3.,-2.],[3.,1.],[-2.,3.]])
    anchor = h.copy()
    anchor[-1] = [5.,1.]
    cut = np.zeros(11)
    a = v.advance(previous,current,h,anchor,1,cut)
    np.testing.assert_array_equal(a>=0,[[0,0],[1,1],[0,0],[0,0],[1,1],[1,0]])
    cut[5] = 1.
    b = v.advance(previous,current,h,anchor,1,cut)
    assert b[2,0]>=0 and b[0,0]<0


def test_multistage_blind_replay_matches_standalone(tmp_path):
    rng = np.random.default_rng(50)
    bank = rng.normal(size=(9,5,55,320)).astype('f')*.02
    for i,d in w.VIEWS:
        bank[:,:,i,d:] = 0.
    names, ids = tuple('abcdefghi'), tuple(map(str,range(45)))
    table = dict(table=rng.normal(size=(4,139))*.01)
    snapshots = tmp_path/'frozen'/'osr'
    snapshots.mkdir(parents=True)
    cfg = dict(wccn_ref='frozen',splits=['a','b','c'])
    probes = bank[[0,7,8],0].copy()
    qids = np.array(['X','Y','Z'])
    old = state = None
    k = 0
    for n,sid in zip([6,7,9],cfg['splits']):
        def register(module,prior):
            return module.Membership.register(names[k:n],ids[5*k:5*n],bank[k:n],previous=prior,
                                              params=None if k else table,space=w.SPACE)
        old, state = register(w,old), register(v,state)
        scores, raw = old.scores(probes,space=w.SPACE)
        np.savez(snapshots/f'pred-{n}.npz',evidence=raw,space=w.SPACE,split=sid,ids=qids,
                 names=names[:n],arms=w.ARMS)
        path = tmp_path/f'versioned-{n}.npz'
        state.save(path)
        state = v.Membership.load(path)
        cached = v.cached_evidence(tmp_path/'next',cfg,state,qids)[0]
        direct = state.scores(probes,space=w.SPACE)[0]
        np.testing.assert_allclose(direct,cached,rtol=1e-8,atol=1e-8)
        np.testing.assert_allclose(direct[:,:6],scores[:,[0,1,2,3,6,7]],atol=1e-8)
        assert np.all(direct[:,7]<=direct[:,6]) and np.all(direct[:,6]<=direct[:,5])
        assert abs(state.verify_one(probes[0],space=w.SPACE)['margin']-direct[0,6])<1e-8
        k = n
    with pytest.raises(ValueError):
        v.cached_evidence(tmp_path/'next',cfg,state,qids[::-1])
    with pytest.raises(ValueError):
        state.gate.replay(None,None,[])

def test_masked_singleton_has_no_admission_path():
    from experiments.osr.admission import history
    h = np.array([[1.,-np.inf],[-1.,-np.inf]])
    cuts = np.zeros((2,3,11))
    cuts[1,1,0] = .5
    cuts[1,2,4:8] = 1.
    z = history(h,h,[1,2],cuts)
    np.testing.assert_allclose(z, np.repeat([[.5],[-1.5]],4,axis=1))
