import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_complement as runner, complement_verifier as m, six_response as six
from experiments.osr import aligned_pagr as frontend
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pgt2_development_and_no_dura_cache():
    c=json.loads(Path("configs/osr_aligned_165.json").read_text())
    check_config(c)
    assert scheme(c) is runner and m.PRIMARY=="birth_span_guard"
    for key in ("dura_ref","dura_plane","pagr_ref","scope","recipe","recovery","recovery_run","recovery_code","member_ref",
                "classifier_ref","aligned_run","splits","evidence_ref","reference_run",
                "input_path","axis_ref","pair_seed","r88_commit","source_bank"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_cohort_identity_and_reduced_system():
    rng=np.random.default_rng(165)
    x=rng.normal(size=(6,38,45))
    K=x@x.swapaxes(1,2)
    models=m.base.band_span.fit(K[:,:30,:30],5)
    cross=K[:,30:,:30]
    diag=np.diagonal(K[:,30:,30:],axis1=1,axis2=2)
    z=m.base.partial_identity.responses(models,cross,diag)
    plan=m.geometry(models)
    u,check,total,energy=m.decompose(z,plan)
    np.testing.assert_allclose(check,0.,atol=1.e-11)
    assert np.isfinite(u).all()
    terms=m.measure(z,plan)
    get=lambda name:terms[:,:,m.CHECKS.index(name)]
    np.testing.assert_allclose(get("level"),get("saturation")+get("geometry"),atol=1.e-11)
    np.testing.assert_allclose(get("common"),get("level")+get("opponent"),atol=1.e-11)
    for v,model in enumerate(models):
        s,t=model.coordinates(cross[v],diag[v])
        res=t-((s@model.solve)*s).sum(1)
        np.testing.assert_allclose(total[:,v],np.log(t/res),atol=1.e-11)
        for j in range(6):
            keep=np.arange(6)!=j
            A=model.normal[np.ix_(keep,keep)]
            removed=t-(np.linalg.solve(A,s[:,keep].T).T*s[:,keep]).sum(1)
            np.testing.assert_allclose(energy[:,v,j],np.log(t/removed),atol=1.e-11)


def test_shared_modes_match_original_and_batch_isolation():
    rng=np.random.default_rng(165)
    x=rng.normal(size=(6,30,44))
    K=x@x.swapaxes(1,2)
    cut,info=m.calibrate(K,0)
    old,_=m.previous.calibrate(K,0)
    assert info["balance"]<1.e-9
    pi=m.geometry(m.base.band_span.fit(K,5))
    z=rng.uniform(-.3,.3,size=(8,6,6))
    a=m.Bank.evidence(z,pi,0,cut)
    b=m.previous.Bank.evidence(z,None,0,old)
    for key in ("common","guard","constant","positive","split","common_guard","uniform"):
        np.testing.assert_allclose(a[:,:,m.MODES.index(key)],b[:,:,m.previous.MODES.index(key)],atol=1.e-8)
    np.testing.assert_allclose(a[:1],m.Bank.evidence(z[:1],pi,0,cut),atol=1.e-10)
    with pytest.raises(ValueError):
        m.Bank.evidence(z,pi[:,:-1],0,cut)


def test_batched_rules_and_nominated_pair_agree(tmp_path):
    rng=np.random.default_rng(165)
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
            assert any(k.startswith("pi_") for k in state.files)
        anchors=runner.load(f,ref)
        _,controls,z,_=list(frontend.choices(ref,rows[-3:],fields[-3:]))[-1]
        table=runner.paired.step(anchors,len(anchors.sizes)-1,z,
            controls[:,:,[frontend.ARMS.index(k) for k in m.base.REFERENCE]],last,m)
        if old:
            assert np.all(table[:,:old,-len(m.RULES):]<=last[:,:,-len(m.RULES):])
        else:
            np.testing.assert_allclose(table[:,:,m.ARMS.index(m.PRIMARY)],table[:,:,m.ARMS.index("locked_clipped")])
        for j in (0,n-1):
            for arm in (m.PRIMARY,"birth_uniform","always_opponent_guard","old_geometry_guard"):
                v=runner.verify(anchors,ref,rows[-2],fields[-2],ref.names[j],space=frontend.INPUT,arm=arm)
                assert v["margin"]==pytest.approx(table[1,j,m.ARMS.index(arm)],abs=1.e-7)
        last,old=table,n
    with pytest.raises(ValueError):
        m.Bank.load(f,ref.names,ref.ids,[6,11],space="alternate")
    with pytest.raises(ValueError):
        runner.load(tmp_path/"anchor-6.npz",ref)
    with pytest.raises(ValueError):
        runner.verify(anchors,ref,rows[-1],fields[-1],"a",space=p.SPACE)
