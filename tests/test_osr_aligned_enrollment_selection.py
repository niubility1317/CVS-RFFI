import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_enrollment_selection as runner, enrollment_selection_verifier as m, six_response as six
from experiments.osr import aligned_pagr as frontend
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pgt2_development_and_no_dura_cache():
    c=json.loads(Path("configs/osr_aligned_174.json").read_text())
    check_config(c)
    assert scheme(c) is runner and m.PRIMARY=="review_direct_calibrated"
    for key in ("dura_ref","dura_plane","pagr_ref","scope","recipe","recovery","recovery_run","recovery_code","member_ref",
                "classifier_ref","aligned_run","splits","evidence_ref","reference_run",
                "input_path","axis_ref","pair_seed","r88_commit","source_bank"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_replay_loads_only_the_arriving_physical_block(tmp_path):
    from experiments.osr.r88_enrollment import incoming
    cfg=json.loads(Path("configs/osr_aligned_174.json").read_text())
    path=tmp_path/cfg["classifier_ref"]/"practical"
    cap=tmp_path/cfg["aligned_run"]/"open_capsule"
    path.mkdir(parents=True)
    cap.mkdir(parents=True)
    sid=cfg["splits"][1]
    names=list("abcdefghijk")
    ids=list(map(str,range(55)))
    np.savez(path/"local-5.npz",version=cfg["classifier_ref"]+"/S0Q0/"+sid,path="S0Q0",
             ids=ids,names=names,f_z_id=np.arange(55),y=np.arange(55)//5)
    def save(block):
        np.savez(cap/(sid+".npz"),ids=block,names=names[6:],split_id=sid,capsule_id=cfg["capsule"],
                 iq=np.zeros((25,2,256),dtype="f"),y=np.arange(25)//5+6)
    save(ids[30:])
    _,_,f=incoming(path,cfg,6,11)
    assert set(f)=={"z_id","observed_iq"} and len(f["observed_iq"])==25
    np.testing.assert_array_equal(f["z_id"],np.arange(30,55))
    save(ids[-1:29:-1])
    with pytest.raises(ValueError):
        incoming(path,cfg,6,11)
    with pytest.raises(ValueError):
        incoming(path,cfg,6,16)


def test_lagged_calibration_and_proposals_are_prefix_only():
    rng=np.random.default_rng(174)
    x=rng.normal(size=(16,5,16,320))
    totals,offsets,details=m.statistics(x[:6],None,None,np.zeros(3))
    assert details["incoming"]==0 and totals[0]==0 and len(set(offsets[:-1]))==1
    p=rng.integers(6,size=25)
    q=rng.integers(11,size=25)
    prior,a,u=m.statistics(x[:11],x[:6],p,totals)
    current,b,v=m.statistics(x,x[:11],q,prior)
    assert tuple(current[:1])==(10.,)
    assert b[2]==pytest.approx(.5*(u["observed"]+v["observed"]))
    assert b[4]==pytest.approx(b[1]+(a[0]-a[1]))
    assert b[0]==pytest.approx(b[1]+(current[1]-current[2])/11)
    assert a[2]==pytest.approx(u["observed"])
    with pytest.raises(ValueError):
        m.statistics(x,x[:11],q,totals)


def test_mismatched_support_proposals_rejected():
    bank=m.Bank()
    bank.names=tuple(range(6))
    for proposals in (None,np.arange(25),np.zeros(24,dtype=int),np.zeros(25)):
        with pytest.raises(ValueError,match="old-gallery proposal"):
            bank.register(None,list(range(11)),list(range(55)),space="input",proposals=proposals)


def test_batched_rules_and_nominated_pair_agree(tmp_path):
    rng=np.random.default_rng(174)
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
        assert len(set(m.ARMS))==len(m.ARMS)==195
        np.testing.assert_allclose(table[:,:,m.ARMS.index("floor_direct_none")],
                                   table[:,:,m.ARMS.index("locked_clipped")])
        if not old:
            np.testing.assert_array_equal(table[:,:,m.ARMS.index("shot_calibrated")],
                                          table[:,:,m.ARMS.index("shot_proxy")])
        cut=anchors.cuts[-1]
        score=m.shot.shot_scores(anchors.raw[n],rows[-3:,:16],cut[:15])[0][:,:,0]
        np.testing.assert_allclose(table[:,:,m.ARMS.index("shot_paired")],score)
        for link in m.LINKS:
            for key in m.KINDS:
                def col(prefix):
                    return table[:,:,m.ARMS.index(prefix+"_"+link+"_"+key)]
                assert (col("floor")<=col("review")).all() and (col("review")<=col("live")).all()
        for j in (0,n-1):
            for arm in (m.PRIMARY,"birth_uniform","renew_pooled","review_difference_none","live_joint_mean_calibrated","floor_direct_mixed"):
                v=runner.verify(anchors,ref,rows[-2],fields[-2],ref.names[j],space=frontend.INPUT,arm=arm)
                assert v["margin"]==pytest.approx(table[1,j,m.ARMS.index(arm)],abs=1.e-7)
        last,old=table,n
    with pytest.raises(ValueError):
        m.Bank.load(f,ref.names,ref.ids,[6,11],space="alternate")
    with pytest.raises(ValueError):
        runner.load(tmp_path/"anchor-6.npz",ref)
    with pytest.raises(ValueError):
        runner.verify(anchors,ref,rows[-1],fields[-1],"a",space=p.SPACE)
