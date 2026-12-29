import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_shot_spread as runner, shot_spread_verifier as m, six_response as six
from experiments.osr import aligned_pagr as frontend
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pgt2_development_and_no_dura_cache():
    c=json.loads(Path("configs/osr_aligned_173.json").read_text())
    check_config(c)
    assert scheme(c) is runner and m.PRIMARY=="review_direct_paired"
    for key in ("dura_ref","dura_plane","pagr_ref","scope","recipe","recovery","recovery_run","recovery_code","member_ref",
                "classifier_ref","aligned_run","splits","evidence_ref","reference_run",
                "input_path","axis_ref","pair_seed","r88_commit","source_bank"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_scale_likelihood_matches_f_pdf():
    from scipy.stats import f
    rng=np.random.default_rng(173)
    theta=rng.normal(size=(2,4))
    logv=rng.normal(size=(31,4))
    for n,k in [(5,4),(6,5),(26,5)]:
        def density(a):
            return f.logpdf(np.exp(logv-a),k-1,(n-1)*(k-1))-a
        np.testing.assert_allclose(m.spread_lr(logv,theta,n,k),
                                   density(theta[0])-density(theta[1]),atol=1.e-10)


def test_within_group_statistics_and_permutation_expectation():
    from itertools import permutations
    rng=np.random.default_rng(173)
    x=rng.normal(size=(2,30,18))
    q=rng.normal(size=(2,7,18))
    cross=q@x.swapaxes(1,2)
    gram=x@x.swapaxes(1,2)
    v,mu,cor=m.measurements(cross,gram,5)
    for i in (0,4):
        z=np.einsum('gp,gkp->gk',q[:,i]-x.mean(1),x-x.mean(1,keepdims=True)).reshape(2,6,5)
        allvars=np.array([np.var(.5*(z[0]+z[1][:,order]),axis=1,ddof=1)
                          for order in permutations(range(5))])
        expect=np.column_stack((np.var(z.mean(0),axis=-1,ddof=1),
                               np.var(z,axis=-1,ddof=1).T,allvars.mean(0)))
        for j in (0,5):
            pool=np.delete(expect,j,0).mean(0)
            np.testing.assert_allclose(v[i,j],np.log(expect[j]/pool),atol=1.e-10)
            assert mu[i,j]==pytest.approx((z[:,j].mean()-np.delete(z,j,axis=1).mean())/np.sqrt(pool[0]))
            assert cor[i,j]==pytest.approx(np.corrcoef(z[:,j])[0,1])


def test_blind_query_role_id_order_and_common_input(tmp_path):
    ids=np.array(['a','b'])
    iq=np.ones((2,2,256),dtype='f')
    f=tmp_path/"query.npz"
    np.savez(f,ids=ids,iq=iq)
    np.testing.assert_array_equal(runner.paired.raw_inputs(f,ids,lambda x:x),iq)
    with pytest.raises(ValueError):
        runner.paired.raw_inputs(f,ids[::-1],lambda x:x)
    np.savez(f,ids=ids,iq=iq,y=np.zeros(2))
    with pytest.raises(ValueError):
        runner.paired.raw_inputs(f,ids,lambda x:x)


def test_no_query_reference_and_shot_order():
    rng=np.random.default_rng(173)
    x=rng.normal(size=(6,5,16,320))
    q=rng.normal(size=(3,16,320))
    theta,affine,info=m.train(x)
    assert info["positive"]==info["negative"]==150
    cut=np.zeros((15,3))
    cut[10:]=np.r_[theta.ravel(),affine.ravel(),0.].reshape(-1,3)
    y=m.shot_scores(x,q,cut)[0]
    np.testing.assert_allclose(y[:1],m.shot_scores(x,q[:1],cut)[0],atol=1.e-10)
    np.testing.assert_allclose(y,m.shot_scores(x[:,[1,2,0,4,3]],q,cut)[0],atol=1.e-10)


def test_batched_rules_and_nominated_pair_agree(tmp_path):
    rng=np.random.default_rng(173)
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
        info=anchors.register(ref.stages[-1][0].gate.gram,ref.names,ref.ids,space=ref.space)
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
        assert len(set(m.ARMS))==len(m.ARMS)==155
        np.testing.assert_allclose(table[:,:,m.ARMS.index("floor_direct_none")],
                                   table[:,:,m.ARMS.index("locked_clipped")])
        for link in m.LINKS:
            for key in m.KINDS:
                def col(prefix):
                    return table[:,:,m.ARMS.index(prefix+"_"+link+"_"+key)]
                assert (col("floor")<=col("review")).all() and (col("review")<=col("live")).all()
        for j in (0,n-1):
            for arm in (m.PRIMARY,"birth_uniform","renew_pooled","review_difference_none","live_joint_mean_paired","floor_direct_permuted"):
                v=runner.verify(anchors,ref,rows[-2],fields[-2],ref.names[j],space=frontend.INPUT,arm=arm)
                assert v["margin"]==pytest.approx(table[1,j,m.ARMS.index(arm)],abs=1.e-7)
        last,old=table,n
    with pytest.raises(ValueError):
        m.Bank.load(f,ref.names,ref.ids,[6,11],space="alternate")
    with pytest.raises(ValueError):
        runner.load(tmp_path/"anchor-6.npz",ref)
    with pytest.raises(ValueError):
        runner.verify(anchors,ref,rows[-1],fields[-1],"a",space=p.SPACE)
