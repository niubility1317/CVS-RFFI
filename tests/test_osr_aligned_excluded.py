import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_excluded as runner, excluded_verifier as m, six_response as six
from experiments.osr import aligned_pagr as frontend
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pgt2_development_and_no_dura_cache():
    c=json.loads(Path("configs/osr_aligned_176.json").read_text())
    check_config(c)
    assert scheme(c) is runner and m.PRIMARY=="review_direct_out"
    for key in ("dura_ref","dura_plane","pagr_ref","scope","recipe","recovery","recovery_run","recovery_code","member_ref",
                "classifier_ref","aligned_run","splits","evidence_ref","reference_run",
                "input_path","axis_ref","pair_seed","r88_commit","source_bank"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_rivals_recentered_without_claim_and_synchronized_weights():
    from scipy.special import softmax
    from scipy.stats import t
    rng=np.random.default_rng(176)
    raw=rng.normal(size=(11,5,16,320))
    probe=rng.normal(size=(4,16,320))
    w=np.array([[.7,.4],[1.2,0.]])
    cut=np.zeros((42,3))
    cut[35:41]=np.r_[w[1],np.eye(2).ravel(),w[0],np.eye(2).ravel(),np.zeros(6)].reshape(6,3)
    np.testing.assert_array_equal(m.weights(cut),w)
    result,tail=m.evidence(raw,probe,cut)
    for j in (0,10):
        alt=raw.copy()
        alt[j]=rng.normal(size=alt[j].shape)*10.
        changed,new_tail=m.evidence(alt,probe,cut)
        np.testing.assert_allclose(changed[:,j],result[:,j],atol=1.e-10)
        assert not np.allclose(new_tail[:,j],tail[:,j])
        excl=np.delete(raw,j,axis=0)
        s=m.shot.packed(excl.reshape(-1,16,320))
        q=m.shot.packed(probe)
        z,mu,_=m.shot.measurements(q@s.swapaxes(1,2),s@s.swapaxes(1,2),5)
        for k,v in enumerate(w):
            y=z[:,:,0]
            logit=v[0]*mu/mu.std(1,keepdims=True)+v[1]*y/y.std(1,keepdims=True)
            b=(softmax(logit,axis=1)*(y-y.mean(1,keepdims=True))).sum(1)
            np.testing.assert_allclose(result[:,j,k],b,atol=1.e-10)
        centered=q-s.mean(1,keepdims=True)
        a=m.shot.packed(raw.reshape(-1,16,320))
        logits=(centered@a.swapaxes(1,2)).mean(0).reshape(4,11,5).mean(2)
        others=np.delete(logits,j,axis=1)
        u=(logits[:,j]-others.mean(1))/(np.sqrt(1.1)*others.std(1,ddof=1))
        np.testing.assert_allclose(tail[:,j],-np.log(11*t.sf(u,9)),atol=1.e-10)
    order=rng.permutation(11)
    reordered,rt=m.evidence(raw[order],probe,cut)
    np.testing.assert_allclose(reordered,result[:,order],atol=1.e-8)
    np.testing.assert_allclose(rt,tail[:,order],atol=1.e-8)


def test_reference_is_five_shot_no_self_and_no_query_batch_coupling():
    rng=np.random.default_rng(1761)
    x=rng.normal(size=(6,5,16,320))
    cut=np.zeros((42,3))
    cut[35,0]=1.
    cut[37,:2]=[.9,.4]
    b=m.center(x,cut)
    a,_=m.evidence(x,x.reshape(30,16,320),cut)
    np.testing.assert_allclose(b,a[np.arange(30),np.arange(30)//5].mean(0),atol=1.e-9)
    cut[41,:2]=b
    q=rng.normal(size=(5,16,320))
    v,tail=m.evidence(x,q,cut)
    r,u=m.evidence(x,q[3:4],cut)
    np.testing.assert_allclose(v[3],r[0],atol=1.e-9)
    np.testing.assert_allclose(tail[3],u[0],atol=1.e-9)


def test_batched_rules_and_nominated_pair_agree(tmp_path):
    rng=np.random.default_rng(176)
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
        for prefix in ('floor','review','live'):
            for key in m.LINKS:
                base=table[:,:,m.ARMS.index(prefix+"_"+key+"_out")]
                guarded=table[:,:,m.ARMS.index(prefix+"_"+key+"_new_guard")]
                np.testing.assert_allclose(base[:,:old or n],guarded[:,:old or n])
                assert (guarded[:,old:]<=base[:,old:]).all()
        cut=anchors.cuts[-1]
        score=m.shot.shot_scores(anchors.raw[n],rows[-3:,:16],cut[:15])[0][:,:,0]
        np.testing.assert_allclose(table[:,:,m.ARMS.index("shot_paired")],score)
        for link in m.LINKS:
            for key in m.KINDS:
                def col(prefix):
                    return table[:,:,m.ARMS.index(prefix+"_"+link+"_"+key)]
                assert (col("floor")<=col("review")).all() and (col("review")<=col("live")).all()
        for j in (0,n-1):
            for arm in (m.PRIMARY,"birth_uniform","renew_pooled","review_difference_none","live_joint_new_guard","floor_direct_mixed"):
                v=runner.verify(anchors,ref,rows[-2],fields[-2],ref.names[j],space=frontend.INPUT,arm=arm)
                assert v["margin"]==pytest.approx(table[1,j,m.ARMS.index(arm)],abs=1.e-7)
        last,old=table,n
    with pytest.raises(ValueError):
        m.Bank.load(f,ref.names,ref.ids,[6,11],space="alternate")
    with pytest.raises(ValueError):
        runner.load(tmp_path/"anchor-6.npz",ref)
    with pytest.raises(ValueError):
        runner.verify(anchors,ref,rows[-1],fields[-1],"a",space=p.SPACE)
