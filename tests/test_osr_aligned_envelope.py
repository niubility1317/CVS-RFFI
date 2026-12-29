import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_envelope as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_135.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_exact_gaussian_profile_for_each_regime():
    w=np.array([[1.,2.,4.,8.]])
    g=np.array([[1.,8.,4.,1.]])
    v=m.values(np.zeros_like(w),w,g,np.array([4.,2.,1.,1.]))
    nll=lambda energy,scale:np.log(scale)+energy/scale
    direct=nll(g,np.maximum(g,2.))-nll(w,np.minimum(w,4.))
    ix=m.MODES.index
    np.testing.assert_allclose(v[:,:,ix("dual")],direct,atol=1.e-12)
    assert np.all(v[:,:,ix("upper")]<=v[:,:,ix("conditional")])
    assert np.all(v[:,:,ix("lower")]>=v[:,:,ix("conditional")])
    assert v[0,2,ix("conditional")]==v[0,2,ix("dual")]


def test_no_anchor_or_cross_record_in_quality():
    rng=np.random.default_rng(521)
    for n in (6,11):
        w=rng.uniform(.1,2.,(4,n))
        g=rng.uniform(.1,2.,(4,n))
        med=m.other_median(w)
        for j in range(n):
            np.testing.assert_allclose(med[:,j],np.median(np.delete(w,j,axis=1),axis=1))
        change=np.arange(1,5)[:,None]
        a=m.values(w,w,g,[1.,1.,1.,1.])
        b=m.values(w,w*change,g*change,[1.,1.,1.,1.])
        j=m.MODES.index("relative")
        np.testing.assert_allclose(a[:,:,j],b[:,:,j],atol=1.e-12)
        np.testing.assert_allclose(a[:1],m.values(w[:1],w[:1],g[:1],[1.,1.,1.,1.]))


def test_unchanged_control_calibration_and_positions():
    rng=np.random.default_rng(547)
    x=rng.normal(size=(30,14))
    q=rng.normal(size=(6,5,*m.SHAPE))+1j*rng.normal(size=(6,5,*m.SHAPE))
    K=x@x.T
    a,_=m.calibrate(K,q)
    old,_=m.prev.calibrate(K,q)
    for name in ("conditional","contrast"):
        np.testing.assert_allclose(a[4:].reshape(2,-1)[:,m.MODES.index(name)],old[:,m.prev.MODES.index(name)])
    perm=[4,2,0,3,1]
    index=np.arange(30).reshape(6,5)[:,perm].ravel()
    b,_=m.calibrate(K[np.ix_(index,index)],q[:,perm])
    np.testing.assert_allclose(a,b,atol=1.e-8)
    with pytest.raises(ValueError):
        m.calibrate(K,q[:,:4])


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(135)
    support=rng.normal(size=(11,5,p.DEPTH,320)).astype('f')*.02
    for j,width in six.band.branch.w.VIEWS:
        support[:,:,j,width:]=0.
    q=rng.normal(size=(3,p.DEPTH,320)).astype('f')*.02
    fields=m.paired(rng.normal(size=(58,2,256)),rng.normal(size=(58,2,256)))
    verifier=m.Bank()
    previous=0
    bank=table=None
    for n in (6,11):
        bank=p.Membership.register(list("abcdefghijk"[previous:n]),list(range(5*previous,5*n)),
            support[previous:n],previous=bank,params=dict(table=rng.normal(size=(4,139))*.01)
            if not previous else None,space=p.SPACE)
        ids=list(range(5*previous,5*n))
        with pytest.raises(ValueError):
            verifier.register(bank,fields[5*previous:5*n],ids[::-1])
        verifier.register(bank,fields[5*previous:5*n],ids)
        previous=n
        f=tmp_path/f"bank-{n}.npz"
        bank.save(f)
        verifier.save(tmp_path/f"rule-{n}.npz")
        with pytest.raises(ValueError):
            m.prev.Bank.load(tmp_path/f"rule-{n}.npz",f)
        verifier=m.Bank.load(tmp_path/f"rule-{n}.npz",f)
        scores=verifier.stages[-1][1].margins(q,fields[-3:])
        s,_,_,z=bank.gate.full(q)
        claims=bank.table(s,z)[:,:,2]
        table=m.update(table,claims,scores)
        assert table.shape==(3,n,len(m.ARMS))
        for j in (0,n-1):
            obs=verifier.verify_claim(q[1],fields[-2],bank.names[j],space=p.SPACE)
            assert obs["margin"]==pytest.approx(table[1,j,m.ARMS.index(m.PRIMARY)],abs=1.e-7)
    with pytest.raises(ValueError):
        m.Bank.load(tmp_path/"rule-11.npz",tmp_path/"bank-6.npz")
    with pytest.raises(ValueError):
        verifier.verify_claim(q[0],fields[-3],"a",space="old")


def test_postscore_decode_distinguishes_controls_from_calibration_columns():
    from tools.osr_identity_competition import activation
    w=np.array([[8.,5.,2.,2.,2.,2.],[1.,1.,4.,3.,3.,3.]])
    g=np.array([[7.,1.,4.,3.,3.,3.],[1.,5.,2.,2.,2.,2.]])
    bounds=np.array([4.,2.,1.,1.])
    cut=np.zeros(len(m.MODES))
    scale=np.ones_like(cut)
    cut[m.MODES.index("absolute")]=-1.
    scale[m.MODES.index("absolute")]=.6
    z=(m.values(w,w,g,bounds)-cut)/scale
    scores=m.update(None,np.zeros_like(w),z)
    rules=np.r_[bounds,cut,scale]
    rows=list(activation(6,np.array([0,6]),np.zeros(2,int),{6:(scores,)},m.ARMS,m.MODES,rules))
    seen=[v for v in rows if v["count"]]
    assert [v["median_w"] for v in seen]==pytest.approx([8.,1.])
    assert [v["median_g"] for v in seen]==pytest.approx([7.,1.])
    assert [v["upper_current"] for v in seen]==[1,0]
    assert [v["lower_current"] for v in seen]==[0,1]
