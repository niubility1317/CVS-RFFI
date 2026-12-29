import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_assignment as runner, assignment_verifier as m, six_response as six
from experiments.osr import aligned_pagr as frontend
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pgt2_development_and_no_dura_cache():
    c=json.loads(Path("configs/osr_aligned_162.json").read_text())
    check_config(c)
    assert scheme(c) is runner and m.PRIMARY=="birth_conditional"
    for key in ("dura_ref","dura_plane","pagr_ref","scope","recipe","recovery","recovery_run","recovery_code","member_ref",
                "classifier_ref","aligned_run","splits","evidence_ref","reference_run",
                "input_path","axis_ref","pair_seed","r88_commit","source_bank"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_exact_six_view_moments_against_enumeration():
    from itertools import permutations
    rng=np.random.default_rng(162)
    X=rng.normal(size=(6,7,12))
    M=X@X.swapaxes(-2,-1)
    d=np.sqrt(np.diagonal(M,axis1=1,axis2=2))
    pi=M/d[:,None,:]/d[:,:,None]
    z=rng.uniform(-.5,.5,size=(3,6,7))
    old=4
    candidate=5
    raw=m.statistics(z,pi,old)[:,candidate]
    p=-pi[:,candidate,:old]
    p-=p.mean(1,keepdims=True)
    w=p/np.linalg.norm(p,axis=1,keepdims=True)
    values=[]
    for order in permutations(range(old)):
        r=z.copy()
        r[:,:,:old]=z[:,:,order]
        deleted=m.base.deleted(r,pi)[:,:,candidate,:old]
        values.append((w*deleted).sum(2).mean(1)/np.sqrt(old))
    exact=np.stack(values)
    np.testing.assert_allclose(raw[:,m.RAW.index("dot")],exact[0],atol=1.e-12)
    np.testing.assert_allclose(raw[:,m.RAW.index("exchangeable")],exact.mean(0),atol=1.e-12)
    np.testing.assert_allclose(raw[:,m.RAW.index("paired_z")],(exact[0]-exact.mean(0))/exact.std(0))
    np.testing.assert_allclose(m.statistics(0.*z,pi,old),0.,atol=1.e-12)


def test_innovation_is_orthogonal_and_adds_to_complete_discriminant():
    rng=np.random.default_rng(162)
    a=rng.normal(size=(100,len(m.RAW)))
    b=rng.normal(size=(72,len(m.RAW)))+.2
    for x in (a,b):
        x[:,10]+=x[:,:6].sum(1)
    W,_=m.linear_rules(a,b)
    cov=.5*(np.cov(a.T,bias=True)+np.cov(b.T,bias=True))
    idx=[0,1,2,3,4,5,10]
    w=np.linalg.solve(cov[np.ix_(idx,idx)],(a.mean(0)-b.mean(0))[idx])
    np.testing.assert_allclose(W[2:,m.MODES.index("joint_lr")][idx],w,atol=1.e-10)
    np.testing.assert_allclose(cov[:6]@W[2:,m.MODES.index("conditional")],0.,atol=1.e-10)
    zero=np.zeros((5,len(m.RAW)))
    assert np.isfinite(m.linear_rules(zero,zero)[0]).all()


def test_batched_rules_and_nominated_pair_agree(tmp_path):
    rng=np.random.default_rng(162)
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
        assert info["trials"]==[n*5*(n-1),n*5]
        f=tmp_path/f"anchor-{n}.npz"
        anchors.save(f)
        anchors=runner.load(f,ref)
        _,controls,z,_=list(frontend.choices(ref,rows[-3:],fields[-3:]))[-1]
        table=runner.paired.step(anchors,len(anchors.sizes)-1,z,
            controls[:,:,[frontend.ARMS.index(k) for k in m.base.REFERENCE]],last,m)
        if old:
            assert np.all(table[:,:old,-len(m.RULES):]<=last[:,:,-len(m.RULES):])
        else:
            np.testing.assert_allclose(table[:,:,m.ARMS.index(m.PRIMARY)],table[:,:,m.ARMS.index("locked_clipped")])
        for j in (0,n-1):
            for arm in (m.PRIMARY,"birth_direct","always_incumbent","old_cycle_cond"):
                v=runner.verify(anchors,ref,rows[-2],fields[-2],ref.names[j],space=frontend.INPUT,arm=arm)
                assert v["margin"]==pytest.approx(table[1,j,m.ARMS.index(arm)],abs=1.e-7)
        last,old=table,n
    with pytest.raises(ValueError):
        m.Bank.load(f,ref.names,ref.ids,[6,11],space="alternate")
    with pytest.raises(ValueError):
        runner.load(tmp_path/"anchor-6.npz",ref)
    with pytest.raises(ValueError):
        runner.verify(anchors,ref,rows[-1],fields[-1],"a",space=p.SPACE)
