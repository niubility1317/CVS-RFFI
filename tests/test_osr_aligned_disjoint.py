import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_disjoint as runner, disjoint_verifier as m, six_response as six
from experiments.osr import aligned_pagr as frontend
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pgt2_development_and_no_dura_cache():
    c=json.loads(Path("configs/osr_aligned_177.json").read_text())
    check_config(c)
    assert scheme(c) is runner and m.PRIMARY=="review_direct_repeat"
    for key in ("dura_ref","dura_plane","pagr_ref","scope","recipe","recovery","recovery_run","recovery_code","member_ref",
                "classifier_ref","aligned_run","splits","evidence_ref","reference_run",
                "input_path","axis_ref","pair_seed","r88_commit","source_bank"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_ordered_disjoint_pairs_vs_enumeration_and_ties():
    from itertools import permutations
    rng=np.random.default_rng(177)
    for k in (4,5):
        a,b=rng.integers(4,size=(2,7,k))
        w=.5+.5*np.sign(a[:,:,None]-b[:,None,:])
        u,v=m.disjoint(w)
        brute=[w[:,i,j]*w[:,h,l] for i,h in permutations(range(k),2) for j,l in permutations(range(k),2)]
        np.testing.assert_allclose(v,np.mean(brute,axis=0))
        np.testing.assert_allclose(u,w.mean((1,2)))
    a=np.array([[1.,1.,1.,0.],[0.,0.,0.,0.],[0.,0.,0.,0.],[0.,0.,0.,0.]])
    b=a.copy()
    b[0,2]=0.
    b[1,0]=1.
    u,v=m.disjoint(np.stack([a,b]))
    assert u[0]==u[1] and v[0]==0. and v[1]>0.


def test_best_alternative_and_past_rival_are_distinct_no_self():
    # With a zero Gram the supplied similarities equal the centered similarities.
    scores=np.array([[10.,10.,10.,10.],[1.,2.,3.,4.],[9.,9.,9.,9.],[5.,6.,7.,8.]])
    c=np.tile(scores.reshape(1,1,-1),(2,1,1))
    g=np.zeros((2,16,16))
    x,d,p=m.features(c,g,4,2)
    assert d[0,0,0]==1. and d[0,0,4]==0.
    assert d[0,2,0]==0. and d[0,2,4]==1.
    assert d[0,0,2]==1.
    assert d[0,3,0]==0. and d[0,3,2]==0.
    assert p.sum()==pytest.approx(1.)
    _,ties,_=m.features(c*0.,g,4,2)
    np.testing.assert_allclose(ties[0,:,:4],np.tile([.5,.25,.5,.25],(4,1)))
    np.testing.assert_allclose(ties[0,:,4],[1/3,1/3,2/3,2/3])


def test_votes_order_invariance_independent_probes_and_hidden_identity(monkeypatch):
    rng=np.random.default_rng(177)
    n,k=6,5
    x=rng.normal(size=(2,n*k,8))
    probes=rng.normal(size=(2,3,8))
    g=x@x.swapaxes(1,2)
    c=probes@x.swapaxes(1,2)
    order=np.array([2,1,3,0,5,4])
    ix=np.array([k*i+rng.permutation(k) for i in order]).ravel()
    for a,b,s in zip(m.features(c,g,k,4),m.features(c[:,:,ix],g[:,ix][:,:,ix],k,4),
                     m.features(c[:,1:2],g,k,4)):
        np.testing.assert_allclose(a[:,order],b,atol=1.e-10)
        np.testing.assert_allclose(a[1],s[0],atol=1.e-10)
    seen=[]
    fn=m.features
    def check(cross,gram,k,old):
        assert k==4 and old==0 and gram.shape==(2,20,20)
        # Unique orthogonal unit enrollment vectors leave no self matches.
        assert not cross.any()
        seen.append(1)
        return fn(cross,gram,k,old)
    monkeypatch.setattr(m,"features",check)
    forms,report=m.calibrate(np.eye(30,16*320).reshape(6,5,16,320))
    assert len(seen)==30 and report["hidden"]==30
    np.testing.assert_allclose(forms,0.,atol=1.e-9)


def test_batched_rules_and_nominated_pair_agree(tmp_path):
    rng=np.random.default_rng(177)
    p=frontend.parent
    rows=rng.normal(size=(58,p.DEPTH,320)).astype("f")*.02
    for j,width in six.band.branch.w.VIEWS:
        rows[:,j,width:]=0.
    fields=frontend.paired(rng.normal(size=(58,2,256)),rng.normal(size=(58,2,256)))
    anchors=m.Bank()
    ref=frontend.Bank()
    old=0
    last=None
    for n in (6,11):
        sl=slice(5*old,5*n)
        ref.register(rows[sl],fields[sl],list("abcdefghijk"[old:n]),list(range(5*old,5*n)),
                     space=frontend.INPUT,params=None if old else dict(table=rng.normal(size=(4,139))*.01))
        anchors.bind_support(ref)
        info=anchors.register(ref.stages[-1][0].gate.gram,ref.names,ref.ids,space=ref.space,
                              proposals=rng.integers(old,size=5*(n-old)) if old else None)
        assert info["trials"]==[n*5*(n-1),n*5,n*5*(n-1)]
        f=tmp_path/f"anchor-{n}.npz"
        anchors.save(f)
        with np.load(f,allow_pickle=False) as state:
            assert not any(k.startswith("pi_") for k in state.files)
        anchors=runner.load(f,ref)
        _,controls,z,_=list(frontend.choices(ref,rows[-3:],fields[-3:]))[-1]
        table=runner.paired.step(anchors,len(anchors.sizes)-1,z,
            controls[:,:,[frontend.ARMS.index(k) for k in m.base.REFERENCE]],last,m,probe=rows[-3:,:16])
        np.testing.assert_allclose(table[:,:,m.ARMS.index("floor_legacy")],
                                   table[:,:,m.ARMS.index("locked_clipped")])
        assert len(set(m.ARMS))==len(m.ARMS)==218
        np.testing.assert_allclose(table[:,:,m.ARMS.index("floor_direct_none")],
                                   table[:,:,m.ARMS.index("locked_clipped")])
        col=lambda key:table[:,:,m.ARMS.index(key)]
        np.testing.assert_allclose(col("shot_repeat"),col("shot_out")+col("shot_separate"))
        np.testing.assert_allclose(col("shot_separate"),col("shot_complete")-col("shot_quadratic"))
        np.testing.assert_allclose(col("shot_arrival")[:,:old or n],col("shot_out")[:,:old or n])
        if old:
            np.testing.assert_allclose(col("shot_arrival")[:,old:],col("shot_repeat")[:,old:])
        cut=anchors.cuts[-1]
        assert info['votes']['positive']==5*n*(n-1)
        original=m.previous.contrasts(anchors.raw[n],rows[-3:,:16],z,cut[:42])[0]
        np.testing.assert_allclose(col("shot_out"),original[:,:,m.previous.KINDS.index('out')])
        for link in m.LINKS:
            for key in m.KINDS:
                def col(prefix):
                    return table[:,:,m.ARMS.index(prefix+"_"+link+"_"+key)]
                assert (col("floor")<=col("review")).all() and (col("review")<=col("live")).all()
        for j in (0,n-1):
            for arm in (m.PRIMARY,"birth_uniform","renew_pooled","review_difference_none","live_joint_arrival","floor_direct_win_mix"):
                v=runner.verify(anchors,ref,rows[-2],fields[-2],ref.names[j],space=frontend.INPUT,arm=arm)
                assert v["margin"]==pytest.approx(table[1,j,m.ARMS.index(arm)],abs=1.e-7)
        last,old=table,n
    with pytest.raises(ValueError):
        m.Bank.load(f,ref.names,ref.ids,[6,11],space="alternate")
    with pytest.raises(ValueError):
        runner.load(tmp_path/"anchor-6.npz",ref)
    with pytest.raises(ValueError):
        runner.verify(anchors,ref,rows[-1],fields[-1],"a",space=p.SPACE)
