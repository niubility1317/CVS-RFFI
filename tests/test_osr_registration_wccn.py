import numpy as np
import pytest

from experiments.osr import axis_transfer, registration_wccn as w
from experiments.osr.score import methods


def test_oas_against_direct_eigendecomposition():
    rng = np.random.default_rng(49)
    for d in (7, 64):
        x = rng.normal(size=(6, 4, d))
        x[..., 0] *= 10
        v, gain, rho = w.shrinkage(x)
        r = x - x.mean(1, keepdims=True)
        cov = np.einsum('cki,ckj->ij',r,r)/18
        assert 0 < rho < 1
        smooth = (1-rho)*cov + rho*np.trace(cov)*np.eye(d)/d
        root = np.eye(d) + (v.T*gain)@v
        np.testing.assert_allclose(root@smooth@root, np.eye(d)*np.trace(cov)*rho/d, atol=1e-10)
        # Adding a constant device signature must not change the nuisance metric.
        a, b, _ = w.shrinkage(x + rng.normal(size=(6,1,d)))
        np.testing.assert_allclose((a.T*b)@a,(v.T*gain)@v,atol=1e-10)
    assert w.shrinkage(np.ones((6,4,32)))[2] == 1.


def test_no_validation_or_query_in_metric_and_replay(tmp_path):
    rng = np.random.default_rng(13)
    x = rng.normal(size=(8,5,55,320)).astype('f')*.015
    for i,d in w.VIEWS:
        x[:,:,i,d:] = 0.
    table = dict(table=rng.normal(size=(4,139))*.02)
    names = tuple('abcdefgh')
    ids = tuple(map(str,range(40)))
    assert methods({'verifier':'registration_wccn'}) == (w.ARMS, w.PRIMARY)
    def enroll(cls):
        return cls.register(names[:6],ids[:30],x[:6],space=w.SPACE,params=table)
    model = enroll(w.Membership)
    assert model.gate.prepared[1] is model.gate.prepared[2]
    old = model.gate.cuts.copy()
    with pytest.raises(ValueError):
        w.Membership.register(names[6:],ids[30:],x[6:],space=w.SPACE,previous=model,params=table)
    with pytest.raises(ValueError):
        w.Membership.register(names[6:],ids[28:38],x[6:],space=w.SPACE,previous=model)
    nxt = w.Membership.register(names[6:],ids[30:],x[6:],space=w.SPACE,previous=model)
    np.testing.assert_allclose(nxt.gate.cuts[:1,:3], old[:,:3], atol=1e-9)
    assert not np.allclose(nxt.gate.cuts[:1,3],old[:,3])
    ref = axis_transfer.Membership.register(names[6:],ids[30:],x[6:],space=w.SPACE,
                                            previous=enroll(axis_transfer.Membership))
    q = x[:3,1].copy()
    a = nxt.scores(q,space=w.SPACE)[0]
    b = ref.scores(q,space=w.SPACE)[0]
    np.testing.assert_allclose(a[:,:4], b[:,[0,1,4,5]], atol=1e-9)
    nxt.save(tmp_path/'state.npz')
    loaded = w.Membership.load(tmp_path/'state.npz')
    single = loaded.verify_one(q[0],space=w.SPACE)
    assert abs(single['margin']-a[0,-1])<1e-9
    assert single['accepted']==(a[0,-1]>=0)
    with pytest.raises(ValueError):
        loaded.verify_one(q[0],space='different')

def test_reopened_old_winner_requires_current_coordinate_replay(tmp_path):
    from experiments.osr import admission
    from experiments.osr.score import opening_rows
    dst = tmp_path/'osr'
    dst.mkdir()
    ids = np.array(['a','b'])
    counts = [1,2]
    cuts = np.zeros((2,4,3,11))
    cuts[1,:,2,4:8] = 1.
    h = np.array([[2.,-1.],[-2.,3.]])
    s = np.full((2,8),-1.)
    s[:,6] = 1.
    s[:,7] = admission.history(h,h,counts,cuts[:,3])[:,1]
    prev = {('raw',1):(np.zeros(2,int),np.full((2,8),-1.))}
    np.savez(dst/'pred-1.npz',ids=ids,evidence=h[:,:1])
    np.savez(dst/'pred-2.npz',ids=ids,evidence=np.tile(h,(1,4)))
    np.savez(dst/'state-2.npz',counts=counts,cuts=cuts)
    def run():
        return opening_rows(tmp_path,'raw',2,1,ids,np.arange(2),np.arange(2),s,
                            prev,w.ARMS,ids,2,cohort=True,separate=True)
    rows,_ = run()
    assert rows[-2]['opened_via_refit']==1 and rows[-2]['opened_old_winner']==1
    assert rows[-1]['opened_via_admission']==1
    s[0,7] = -1.
    with pytest.raises(ValueError,match='replay mismatch'):
        run()
