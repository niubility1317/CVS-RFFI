import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_anchors as runner, anchor_verifier as m, six_response as six
from experiments.osr import aligned_pagr as frontend
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pgt2_development_and_no_dura_cache():
    c=json.loads(Path("configs/osr_aligned_161.json").read_text())
    check_config(c)
    assert scheme(c) is runner and m.PRIMARY=="birth_incumbent"
    for key in ("dura_ref","dura_plane","pagr_ref","scope","recipe","recovery","recovery_run","recovery_code","member_ref",
                "classifier_ref","aligned_run","splits","evidence_ref","reference_run",
                "input_path","axis_ref","pair_seed","r88_commit","source_bank"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_removing_one_name_matches_reduced_ridge_solve():
    rng=np.random.default_rng(161)
    x=rng.normal(size=(6,35,45))
    g=x@x.swapaxes(1,2)
    models=m.band_span.fit(g[:,:30,:30],5)
    cross=g[:,30:,:30]
    diag=np.diagonal(g[:,30:,30:],axis1=1,axis2=2)
    raw=m.partial_identity.responses(models,cross,diag)
    result=m.deleted(raw,m.precision(models))
    for v,model in enumerate(models):
        u,total=model.coordinates(cross[v],diag[v])
        for j in range(6):
            keep=np.arange(6)!=j
            inverse=np.linalg.inv(model.normal[np.ix_(keep,keep)])
            b=u[:,keep]@inverse
            energy=total-(b*u[:,keep]).sum(1)
            expected=b/np.sqrt(energy[:,None]*np.diag(inverse)+b*b)
            np.testing.assert_allclose(result[:,v,j][:,keep],expected,atol=1.e-10)
    with pytest.raises(ValueError):
        m.deleted(np.ones_like(raw),m.precision(models))


def test_anchor_permutations_and_zero_information():
    rng=np.random.default_rng(161)
    x=rng.normal(size=(6,11,16))
    g=x@x.swapaxes(1,2)
    d=np.sqrt(np.diagonal(g,axis1=1,axis2=2))
    pi=g/d[:,:,None]/d[:,None,:]
    r=rng.uniform(-.3,.3,size=(8,6,11))
    order=np.r_[rng.permutation(6),6+rng.permutation(5)]
    values=m.scores(r,pi,6)
    other=m.scores(r[:,:,order],pi[:,order][:,:,order],6)
    good=np.arange(len(m.MODES))!=m.MODES.index("shifted")
    np.testing.assert_allclose(values[:,order][:,:,good],other[:,:,good],atol=1.e-10)
    assert np.all(m.scores(r*0,pi,6)==0)


def test_batched_rules_and_nominated_pair_agree(tmp_path):
    rng=np.random.default_rng(161)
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
        pi=m.precision(ref.stages[-1][0].gate.models)
        cut,sd=anchors.cuts[-1]
        extra=(m.scores(z,pi,old)-cut)/sd
        table=m.update(last,controls[:,:,[frontend.ARMS.index(k) for k in m.REFERENCE]],extra)
        if old:
            assert np.all(table[:,:old,-len(m.RULES):]<=last[:,:,-len(m.RULES):])
        else:
            np.testing.assert_allclose(table[:,:,m.ARMS.index(m.PRIMARY)],table[:,:,m.ARMS.index("locked_clipped")])
        for j in (0,n-1):
            for arm in (m.BASELINE,m.PRIMARY,"birth_direct","always_incumbent","old_shifted"):
                v=runner.verify(anchors,ref,rows[-2],fields[-2],ref.names[j],space=frontend.INPUT,arm=arm)
                assert v["margin"]==pytest.approx(table[1,j,m.ARMS.index(arm)],abs=1.e-7)
        last,old=table,n
    with pytest.raises(ValueError):
        m.Bank.load(f,ref.names,ref.ids,[6,11],space="alternate")
    with pytest.raises(ValueError):
        runner.load(tmp_path/"anchor-6.npz",ref)
    with pytest.raises(ValueError):
        runner.verify(anchors,ref,rows[-1],fields[-1],"a",space=p.SPACE)


def test_another_feature_provider_without_recovery_code(tmp_path):
    rng=np.random.default_rng(417)
    bank=m.Bank()
    names=tuple("abcdef")
    ids=tuple(range(30))
    data=rng.normal(size=(6,30,36))
    K=data@data.swapaxes(1,2)
    bank.register(K,names,ids,space="test-v1")
    file=tmp_path/"state.npz"
    bank.save(file)
    bank=m.Bank.load(file,names,ids,[6],space="test-v1")
    frame=rng.uniform(-.2,.2,size=(6,6)),np.ones(6)*.1,np.ones(6)*-.3
    assert bank.verify("b",[frame],space="test-v1")["accepted"]
    with pytest.raises(ValueError):
        bank.verify("b",[frame],space="test-v2")
    with pytest.raises(ValueError):
        bank.register(K,names,ids,space="test-v2")


def test_base_rule_skips_unregistered_prefix_and_enforces_history():
    def call(name,frames,space="radio-v1"):
        return m.baseline(("a","b","c"),(2,3),name,frames,registered_space="radio-v1",space=space)
    early=None,np.array([-.2,-.3]),np.array([-.6,.8])
    current=None,np.array([.9,.6,-.7]),np.array([-.1,-.2,.4])
    assert not call("a",[early,current])["accepted"]
    assert call("b",[early,current])["margin"]==pytest.approx(np.tanh(.4))
    assert call("c",[None,current])["output"]=="c"
    with pytest.raises(ValueError):
        call("a",[early,current],"radio-v2")
    with pytest.raises(ValueError):
        call("a",[current])
