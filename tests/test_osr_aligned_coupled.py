import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_coupled as runner, coupled_verifier as m, six_response as six
from experiments.osr import aligned_pagr as frontend
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pgt2_development_and_no_dura_cache():
    c=json.loads(Path("configs/osr_aligned_169.json").read_text())
    check_config(c)
    assert scheme(c) is runner and m.PRIMARY=="select_matched"
    for key in ("dura_ref","dura_plane","pagr_ref","scope","recipe","recovery","recovery_run","recovery_code","member_ref",
                "classifier_ref","aligned_run","splits","evidence_ref","reference_run",
                "input_path","axis_ref","pair_seed","r88_commit","source_bank"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_literal_equal_gallery_pairs_with_ties_and_real_exclusions():
    rng=np.random.default_rng(169)
    n=6
    folds=[]
    cut=np.ones((9,3))
    cut[:8,2]=[0,1,1,0,0,0,0,0]
    for k in range(n):
        for f in range(5):
            z=rng.integers(0,4,size=(n,6,n-1)).astype(float)
            folds.append((z,None,0,np.arange(n)!=k,k))
    x,y,w,mass=m.exchanges(folds,cut,n)
    t=0
    for f in range(5):
        for i in range(n):
            for k in range(n):
                for j in range(n):
                    if len({i,k,j})<3:
                        continue
                    joint=[]
                    for a,absent in ((x,k),(y,i)):
                        z,_,_,keep,_=folds[absent*5+f]
                        col=list(np.flatnonzero(keep)).index(j)
                        same=z[i,0,col]
                        rest=np.delete(z[i,0],col)
                        np.testing.assert_allclose(a[t],[same,np.log(np.mean(np.exp(rest))),rest.max(),rest.mean()])
                        wins=z[i]==z[i].max(1,keepdims=True)
                        joint.append((wins/wins.sum(1,keepdims=True))[:,col])
                    assert w[t]==pytest.approx((n*np.minimum(*joint).mean()+1/(n-2))/(n+1))
                    t+=1
    assert t==len(w)==5*n*(n-1)*(n-2) and 0<=mass<=1


def test_conditional_logratio_equals_difference_of_joint_and_nominee():
    from scipy.stats import multivariate_normal,norm
    rng=np.random.default_rng(169)
    x=rng.normal(size=(50,4))
    y=rng.normal(size=x.shape)+.4
    w=rng.uniform(size=len(x))
    w/=w.sum()
    theta,_=m.projection(x,y,w,1)
    a,b=x[:,:2],y[:,:2]
    ma,mb=w@a,w@b
    cov=.5*(((a-ma).T*w)@(a-ma)+((b-mb).T*w)@(b-mb))
    joint=lambda u:multivariate_normal.logpdf(a,mean=u,cov=cov)-norm.logpdf(a[:,0],u[0],np.sqrt(cov[0,0]))
    np.testing.assert_allclose(a@theta[1:]+theta[0],joint(ma)-joint(mb),atol=1.e-11)


def test_reopen_only_when_member_correction_and_new_evidence_all_pass():
    c=np.ones((4,6))
    r=np.ones_like(c)
    r[1,0]=-1.
    lr=np.zeros_like(c)
    lr[:,3:]=1.
    lr[2,3:]=-1.
    lr[3,0]=2.
    cut=np.zeros((14,3))
    cut[9:,0]=1.
    cut[9,1]=-1.
    x,_,_,a,b=m.local(c,r,lr,3,cut)
    release=m.revise("select",-1.,x,a,b,3,6)
    assert (release[:,0,0]>=0).tolist()==[True,False,False,False]
    assert np.all(release<=x)
    np.testing.assert_array_equal(m.revise("select",1.,x,a,b,3,6),x)


def test_batched_rules_and_nominated_pair_agree(tmp_path):
    rng=np.random.default_rng(169)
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
        info=anchors.register(ref.stages[-1][0].gate.gram,ref.names,ref.ids,space=ref.space)
        assert info["trials"]==[n*5*(n-1),n*5,n*5*(n-1)]
        f=tmp_path/f"anchor-{n}.npz"
        anchors.save(f)
        with np.load(f,allow_pickle=False) as state:
            assert not any(k.startswith("pi_") for k in state.files)
        anchors=runner.load(f,ref)
        _,controls,z,_=list(frontend.choices(ref,rows[-3:],fields[-3:]))[-1]
        table=runner.paired.step(anchors,len(anchors.sizes)-1,z,
            controls[:,:,[frontend.ARMS.index(k) for k in m.base.REFERENCE]],last,m)
        np.testing.assert_allclose(table[:,:,m.ARMS.index("floor_legacy")],
                                   table[:,:,m.ARMS.index("locked_clipped")])
        assert len(set(m.ARMS))==len(m.ARMS)==103
        np.testing.assert_allclose(table[:,:,m.ARMS.index("floor_unchanged")],
                                   table[:,:,m.ARMS.index("locked_clipped")])
        for key in m.TERMS:
            def col(prefix):
                return table[:,:,m.ARMS.index(prefix+"_"+key)]
            assert (col("floor")<=col("select")).all() and (col("select")<=col("relax")).all()
            assert (col("relax")<=col("live")).all()
        for j in (0,n-1):
            for arm in (m.PRIMARY,"birth_uniform","renew_pooled","relax_peak","select_unchanged","floor_average"):
                v=runner.verify(anchors,ref,rows[-2],fields[-2],ref.names[j],space=frontend.INPUT,arm=arm)
                assert v["margin"]==pytest.approx(table[1,j,m.ARMS.index(arm)],abs=1.e-7)
        last,old=table,n
    with pytest.raises(ValueError):
        m.Bank.load(f,ref.names,ref.ids,[6,11],space="alternate")
    with pytest.raises(ValueError):
        runner.load(tmp_path/"anchor-6.npz",ref)
    with pytest.raises(ValueError):
        runner.verify(anchors,ref,rows[-1],fields[-1],"a",space=p.SPACE)
