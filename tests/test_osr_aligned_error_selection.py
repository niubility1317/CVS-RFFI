import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_error_selection as runner, error_selection_verifier as m, six_response as six
from experiments.osr import aligned_pagr as frontend
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pgt2_development_and_no_dura_cache():
    c=json.loads(Path("configs/osr_aligned_180.json").read_text())
    check_config(c)
    assert scheme(c) is runner and m.PRIMARY=="review_direct_selected"
    for key in ("dura_ref","dura_plane","pagr_ref","scope","recipe","recovery","recovery_run","recovery_code","member_ref",
                "classifier_ref","aligned_run","splits","evidence_ref","reference_run",
                "input_path","axis_ref","pair_seed","r88_commit","source_bank"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_probability_of_error_preserved_and_not_renormalized():
    from scipy.special import softmax
    z=np.array([[7.,.4,.6],[-1.,.4,.6]])
    y=np.array([0,0])
    a=m.choices(z,y,1.,False)
    b=m.choices(z,y,1.,True)
    np.testing.assert_allclose(a.sum(1),1-softmax(z,axis=1)[:,0])
    np.testing.assert_allclose(a/a.sum(1,keepdims=True),b)
    np.testing.assert_allclose(b[0],b[1])
    assert np.all(a[:,0]==0.) and a[0].sum()<.01 and a[1].sum()>.8
    np.testing.assert_allclose(m.winners(np.array([[2.,2.,1.]])),[[.5,.5,0.]])


def test_regularized_inverse_temperature_and_forced_baseline():
    from scipy.special import logsumexp
    from scipy.optimize import minimize_scalar
    rng=np.random.default_rng(180)
    x=rng.normal(size=(6,5,16,320))
    a,b,y=m.folds(x)
    z=a[:,:,4]
    def objective(t):
        return .5*(t-1.)**2+6*(logsumexp(t*z,axis=1)-t*z[np.arange(len(y)),y]).mean()
    ref=minimize_scalar(objective,bounds=(0.,10.),method='bounded')
    assert m.temperature(z,y,6)==pytest.approx(ref.x,abs=1.e-5)
    assert m.temperature(-np.eye(6)*20,np.arange(6),6)==0.
    state,info=m.calibrate(x)
    assert info['forced']['mass']==pytest.approx(1.) and 0<info['natural']['mass']<1.
    assert info['natural']['effective_rows']<=len(y)+1.e-8
    old,_=m.prior.calibrate(x)
    assert state.reshape(9,8)[2,2]==pytest.approx(old.ravel()[9])
    assert state.reshape(9,8)[2,7]==pytest.approx(-old.ravel()[9]*old.ravel()[2])
    assert a.shape==(150,5,7) and b.shape==(30,5,7)
    np.testing.assert_array_equal(y,np.tile(np.arange(5),30))


def test_batched_rules_and_nominated_pair_agree(tmp_path):
    rng=np.random.default_rng(180)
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
        assert len(set(m.ARMS))==len(m.ARMS)==217
        np.testing.assert_allclose(table[:,:,m.ARMS.index("floor_direct_none")],
                                   table[:,:,m.ARMS.index("locked_clipped")])
        col=lambda key:table[:,:,m.ARMS.index(key)]
        np.testing.assert_allclose(col("shot_selected"),col("shot_out")+col("shot_natural"))
        np.testing.assert_allclose(col("shot_member"),col("shot_out")+col("shot_forced"))
        np.testing.assert_allclose(col("shot_arrival")[:,:old or n],col("shot_out")[:,:old or n])
        if old:
            np.testing.assert_allclose(col("shot_arrival")[:,old:],col("shot_selected")[:,old:])
        assert info['error_selection']['known']==5*n*(n-1)
        original=m.previous.contrasts(anchors.raw[n],rows[-3:,:16],z,anchors.cuts[-1][:42])[0]
        np.testing.assert_allclose(col("shot_out"),original[:,:,m.previous.KINDS.index('out')])
        for link in m.LINKS:
            for key in m.KINDS:
                def col(prefix):
                    return table[:,:,m.ARMS.index(prefix+"_"+link+"_"+key)]
                assert (col("floor")<=col("review")).all() and (col("review")<=col("live")).all()
        for j in (0,n-1):
            for arm in (m.PRIMARY,"birth_uniform","renew_pooled","review_difference_none","live_joint_arrival","floor_direct_both"):
                v=runner.verify(anchors,ref,rows[-2],fields[-2],ref.names[j],space=frontend.INPUT,arm=arm)
                assert v["margin"]==pytest.approx(table[1,j,m.ARMS.index(arm)],abs=1.e-7)
        last,old=table,n
    with pytest.raises(ValueError):
        m.Bank.load(f,ref.names,ref.ids,[6,11],space="alternate")
    with pytest.raises(ValueError):
        runner.load(tmp_path/"anchor-6.npz",ref)
    with pytest.raises(ValueError):
        runner.verify(anchors,ref,rows[-1],fields[-1],"a",space=p.SPACE)
