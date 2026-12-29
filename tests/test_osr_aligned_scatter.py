import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_scatter as runner, scatter_verifier as m, six_response as six
from experiments.osr import aligned_pagr as frontend
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pgt2_development_and_no_dura_cache():
    c=json.loads(Path("configs/osr_aligned_178.json").read_text())
    check_config(c)
    assert scheme(c) is runner and m.PRIMARY=="review_direct_pattern"
    for key in ("dura_ref","dura_plane","pagr_ref","scope","recipe","recovery","recovery_run","recovery_code","member_ref",
                "classifier_ref","aligned_run","splits","evidence_ref","reference_run",
                "input_path","axis_ref","pair_seed","r88_commit","source_bank"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_coordinate_scaling_and_exact_permutation_expectation():
    from itertools import permutations
    rng=np.random.default_rng(178)
    n,k=6,4
    support=rng.normal(size=(16,n*k,11))
    probe=rng.normal(size=(16,3,11))
    gram=support@support.swapaxes(1,2)
    cross=probe@support.swapaxes(1,2)
    s,_=m.scatter(cross,gram,k)
    scales=rng.uniform(.02,6.,size=(16,1,1))
    z,_=m.scatter(cross*scales,gram*scales,k)
    np.testing.assert_allclose(s,z,atol=1.e-9)
    np.testing.assert_allclose(np.diagonal(s,axis1=2,axis2=3).mean(1),1.)
    isolated=m.scatter(cross[:,2:3],gram,k)[0]
    np.testing.assert_allclose(isolated,s[2:3])
    ix=np.arange(n*k).reshape(n,k)
    generated=[]
    for perm in permutations(range(k)):
        order=np.broadcast_to(ix,(16,n,k)).copy()
        order[0]=ix[:,perm]
        idx=order.reshape(16,n*k)
        v=np.arange(16)[:,None,None]
        g=gram[v,idx[:,:,None],idx[:,None,:]]
        q=cross[v,np.arange(3)[None,:,None],idx[:,None,:]]
        generated.append(m.scatter(q,g,k)[0])
    avg=np.mean(generated,axis=0)
    np.testing.assert_allclose(avg[:,:,0,1:],0.,atol=1.e-10)
    np.testing.assert_allclose(avg[:,:,0,0],s[:,:,0,0])
    np.testing.assert_allclose(avg[:,:,1:,1:],s[:,:,1:,1:])


def test_covariance_projection_contrast_and_no_self_trial():
    raw=np.eye(30,16*320).reshape(6,5,16,320)
    a,b,p=m.trials(raw)
    assert (a.shape,b.shape)==((150,16,16),(150,16,16)) and np.isclose(p.sum(),1)
    np.testing.assert_allclose(a,0.,atol=1.e-9)
    np.testing.assert_allclose(b,0.,atol=1.e-9)
    model,stats=m.calibrate(raw)
    assert not np.any(stats['weight']) and stats['residual']==0.
    rng=np.random.default_rng(178)
    raw=rng.normal(size=raw.shape)
    model,stats=m.calibrate(raw)
    a,b,p=m.trials(raw)
    forms=m.kernels(a.mean(0),np.einsum('i,ijk->jk',p,b),len(raw))
    terms,_=m.score_scatter(a[None],model,len(raw))
    assert np.isfinite(terms).all()
    for i,j in ((0,1),(1,2),(2,4),(3,5),(4,6),(5,7)):
        pred=[(np.trace(s@forms[i])-stats['mu'][i])*stats['weight'][i] for s in a]
        np.testing.assert_allclose(pred,terms[j][0],atol=1.e-7)
    x,y=m.projections(a,forms),m.projections(b,forms)
    x,y=x-x.mean(0),y-p@y
    residual=sum((z[:,1]-stats["beta"]*z[:,0])*z[:,0]@w
                 for z,w in [(x,np.ones(len(x))/len(x)),(y,p)])
    assert abs(residual)<1.e-8


def test_batched_rules_and_nominated_pair_agree(tmp_path):
    rng=np.random.default_rng(178)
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
        assert len(set(m.ARMS))==len(m.ARMS)==215
        np.testing.assert_allclose(table[:,:,m.ARMS.index("floor_direct_none")],
                                   table[:,:,m.ARMS.index("locked_clipped")])
        col=lambda key:table[:,:,m.ARMS.index(key)]
        np.testing.assert_allclose(col("shot_pattern"),col("shot_out")+col("shot_delta"))
        np.testing.assert_allclose(col("shot_optimized"),col("shot_diagonal")+col("shot_delta"))
        np.testing.assert_allclose(col("shot_arrival")[:,:old or n],col("shot_out")[:,:old or n])
        if old:
            np.testing.assert_allclose(col("shot_arrival")[:,old:],col("shot_pattern")[:,old:])
        assert info['scatter']['pos']==5*n*(n-1)
        original=m.previous.contrasts(anchors.raw[n],rows[-3:,:16],z,anchors.cuts[-1][:42])[0]
        np.testing.assert_allclose(col("shot_out"),original[:,:,m.previous.KINDS.index('out')])
        for link in m.LINKS:
            for key in m.KINDS:
                def col(prefix):
                    return table[:,:,m.ARMS.index(prefix+"_"+link+"_"+key)]
                assert (col("floor")<=col("review")).all() and (col("review")<=col("live")).all()
        for j in (0,n-1):
            for arm in (m.PRIMARY,"birth_uniform","renew_pooled","review_difference_none","live_joint_arrival","floor_direct_full_mix"):
                v=runner.verify(anchors,ref,rows[-2],fields[-2],ref.names[j],space=frontend.INPUT,arm=arm)
                assert v["margin"]==pytest.approx(table[1,j,m.ARMS.index(arm)],abs=1.e-7)
        last,old=table,n
    with pytest.raises(ValueError):
        m.Bank.load(f,ref.names,ref.ids,[6,11],space="alternate")
    with pytest.raises(ValueError):
        runner.load(tmp_path/"anchor-6.npz",ref)
    with pytest.raises(ValueError):
        runner.verify(anchors,ref,rows[-1],fields[-1],"a",space=p.SPACE)
