import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_renewal as runner, renewal_verifier as m, six_response as six
from experiments.osr import aligned_pagr as frontend
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pgt2_development_and_no_dura_cache():
    c=json.loads(Path("configs/osr_aligned_168.json").read_text())
    check_config(c)
    assert scheme(c) is runner and m.PRIMARY=="renew_pooled"
    for key in ("dura_ref","dura_plane","pagr_ref","scope","recipe","recovery","recovery_run","recovery_code","member_ref",
                "classifier_ref","aligned_run","splits","evidence_ref","reference_run",
                "input_path","axis_ref","pair_seed","r88_commit","source_bank"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_mixture_matches_explicit_alternatives_and_is_permutation_equivariant():
    rng=np.random.default_rng(168)
    c,r=rng.normal(size=(2,11,6))
    x=rng.normal(size=(11,6,3))
    p=.64
    z=m.terms(c,r,x,p)
    for j in range(6):
        avg=np.exp(np.delete(x[:,:,2],j,axis=1)).mean(1)
        other=np.exp(r[:,j]/2)*np.sqrt(avg)
        nominee=np.exp(c[:,j]+.5*x[:,j,2])
        np.testing.assert_allclose(z[:,j,0],np.log(p*nominee+(1.-p)*other))
    perm=rng.permutation(6)
    np.testing.assert_allclose(m.terms(c[:,perm],r[:,perm],x[:,perm],p),z[:,perm],atol=1.e-10)
    assert np.isfinite(m.terms(c,r,x*1.e5,p)).all()
    x.fill(0)
    c.fill(-30)
    r.fill(.01)
    assert (m.terms(c,r,x,p)[:,:,0]<0).all()


def test_weighted_history_can_reverse_and_reject_without_inheriting_a_new_name():
    assert m.blend('renew',-1.,2.,6,11)>0.
    assert m.blend('renew',1.,-2.,6,11)<0.
    assert m.blend('floor',-1.,2.,6,11)<0.
    rng=np.random.default_rng(168)
    old=None
    for n in (6,11,16,26):
        v=rng.normal(size=(5,n,3))
        controls=rng.normal(size=(5,n,len(m.base.REFERENCE)))
        cut=np.ones((9,3))*.5
        table=m.update(old,controls,v,modes=m.MODES,cut=cut)
        count=old.shape[1] if old is not None else 0
        def score(k):
            return table[:,:,m.ARMS.index(k)]
        idx=m.ARMS.index('renew_pooled')
        np.testing.assert_array_equal(score('live_pooled')[:,count:],score('renew_pooled')[:,count:])
        if old is not None:
            np.testing.assert_allclose(n*score('renew_pooled')[:,:count],count*old[:,:,idx]
                                       +(n-count)*score('live_pooled')[:,:count])
        old=table


def test_cross_space_and_heldout_calibration():
    rng=np.random.default_rng(168)
    x=rng.normal(size=(6,30,37))
    K=x@x.swapaxes(1,2)
    cut,stats=m.calibrate(K,0)
    assert 0<stats["prior"]<1
    z=rng.normal(size=(17,6,6))
    matched=m.sel.Bank.evidence(z,None,0,m.sel.calibrate(K,0)[0])
    new=m.Bank.evidence(z,None,0,cut)
    np.testing.assert_array_equal(new[:,:,0],matched[:,:,m.sel.MODES.index("uniform")])
    np.testing.assert_allclose(new[:1],m.Bank.evidence(z[:1],None,0,cut))
    bad=m.Bank()
    with pytest.raises(ValueError):
        bad.register(K,tuple(range(6)),tuple(range(29)),space="A")


def test_batched_rules_and_nominated_pair_agree(tmp_path):
    rng=np.random.default_rng(168)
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
        for j in (0,n-1):
            for arm in (m.PRIMARY,"birth_uniform","live_alternative","floor_legacy","renew_mean_other"):
                v=runner.verify(anchors,ref,rows[-2],fields[-2],ref.names[j],space=frontend.INPUT,arm=arm)
                assert v["margin"]==pytest.approx(table[1,j,m.ARMS.index(arm)],abs=1.e-7)
        last,old=table,n
    with pytest.raises(ValueError):
        m.Bank.load(f,ref.names,ref.ids,[6,11],space="alternate")
    with pytest.raises(ValueError):
        runner.load(tmp_path/"anchor-6.npz",ref)
    with pytest.raises(ValueError):
        runner.verify(anchors,ref,rows[-1],fields[-1],"a",space=p.SPACE)
