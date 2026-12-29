import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_alternative as runner, alternative_verifier as m, six_response as six
from experiments.osr import aligned_pagr as frontend
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pgt2_development_and_no_dura_cache():
    c=json.loads(Path("configs/osr_aligned_164.json").read_text())
    check_config(c)
    assert scheme(c) is runner and m.PRIMARY=="birth_guard"
    for key in ("dura_ref","dura_plane","pagr_ref","scope","recipe","recovery","recovery_run","recovery_code","member_ref",
                "classifier_ref","aligned_run","splits","evidence_ref","reference_run",
                "input_path","axis_ref","pair_seed","r88_commit","source_bank"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_cross_check_uses_other_families_and_excludes_claim():
    rng=np.random.default_rng(164)
    z=rng.normal(size=(8,6,11))
    s,v=m.groups(z)
    stats=m.alternative(z,np.zeros(3))
    for j in range(11):
        expected=[]
        for family in range(3):
            pick=s[:,family].copy()
            pick[:,j]=-np.inf
            expected.append(v[np.arange(len(z)),family,pick.argmax(1)])
        np.testing.assert_allclose(stats[:,j,0],np.mean(expected,axis=0),atol=1.e-12)
        alt=z.copy()
        alt[:,:,j]+=10.
        np.testing.assert_allclose(stats[:,j,:-1],m.alternative(alt,np.zeros(3))[:,j,:-1],atol=1.e-12)
    np.testing.assert_allclose(stats[:,:,0],stats[:,:,3])
    w=m.choose(np.ones((1,4)))[0]
    np.testing.assert_allclose(w,(1.-np.eye(4))/3.)


def test_guard_only_relaxes_original_penalty():
    u=np.linspace(-4,4,65)[:,None]
    x=m.protect(u,np.linspace(-8,8,33))
    assert (x>=u).all() and (x<=np.maximum(0.,u)).all()
    np.testing.assert_array_equal(x[:,:17],np.broadcast_to(u,(65,17)))
    np.testing.assert_array_equal(x[32:],np.broadcast_to(u[32:],(33,33)))


def test_support_only_calibration_and_original_controls():
    rng=np.random.default_rng(164)
    x=rng.normal(size=(6,30,46))
    K=x@x.swapaxes(1,2)
    cut,info=m.calibrate(K,0)
    assert info["mass"][1]==30
    assert info["mass"][0]==pytest.approx((1.-info["true_top"])*150)
    ref,_=m.nomination.calibrate(K,0)
    z=rng.uniform(-.5,.5,size=(2,6,6))
    table=m.Bank.evidence(z,None,0,cut)
    control=m.nomination.Bank.evidence(z,None,0,ref)
    for name in ("uniform","direct"):
        np.testing.assert_allclose(table[:,:,m.MODES.index(name)],control[:,:,m.nomination.MODES.index(name)])
    np.testing.assert_allclose(table[0],m.Bank.evidence(z[:1],None,0,cut)[0])


def test_batched_rules_and_nominated_pair_agree(tmp_path):
    rng=np.random.default_rng(164)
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
        if old:
            assert np.all(table[:,:old,-len(m.RULES):]<=last[:,:,-len(m.RULES):])
        else:
            np.testing.assert_allclose(table[:,:,m.ARMS.index(m.PRIMARY)],table[:,:,m.ARMS.index("locked_clipped")])
        for j in (0,n-1):
            for arm in (m.PRIMARY,"birth_uniform","always_residual_guard","old_same_guard"):
                v=runner.verify(anchors,ref,rows[-2],fields[-2],ref.names[j],space=frontend.INPUT,arm=arm)
                assert v["margin"]==pytest.approx(table[1,j,m.ARMS.index(arm)],abs=1.e-7)
        last,old=table,n
    with pytest.raises(ValueError):
        m.Bank.load(f,ref.names,ref.ids,[6,11],space="alternate")
    with pytest.raises(ValueError):
        runner.load(tmp_path/"anchor-6.npz",ref)
    with pytest.raises(ValueError):
        runner.verify(anchors,ref,rows[-1],fields[-1],"a",space=p.SPACE)
