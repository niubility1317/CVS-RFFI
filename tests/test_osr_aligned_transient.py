import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_transient as runner, transient_verifier as m, six_response as six
from experiments.osr import aligned_pagr as frontend
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pgt2_development_and_no_dura_cache():
    c=json.loads(Path("configs/osr_aligned_181.json").read_text())
    check_config(c)
    assert scheme(c) is runner and m.PRIMARY=="review_direct_snapshot_selected"
    for key in ("score_ref","dura_ref","dura_plane","pagr_ref","scope","recipe","recovery","recovery_run","recovery_code","member_ref",
                "classifier_ref","aligned_run","splits","evidence_ref","reference_run",
                "input_path","axis_ref","pair_seed","r88_commit","source_bank"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_unbound_rejects_proposals_and_wrong_roster(tmp_path):
    names=("a","b")
    ids=np.arange(3)
    base=dict(space=runner.source.SPACE,split="test",ids=ids,names=names,arms=runner.source.ARMS,
              scores=np.zeros((3,2,len(runner.source.ARMS))))
    f=tmp_path/"x.npz"
    np.savez(f,**base)
    a,b=runner.unbound(f,ids,names,"test")
    assert a.shape==b.shape==(3,2,len(m.source.ARMS))
    for change in (dict(y=ids),dict(truth=ids),dict(space="other"),dict(names=names[::-1]),dict(ids=ids[::-1]),
                   dict(scores=base["scores"][:1]),dict(scores=base["scores"]+np.nan)):
        np.savez(f,**dict(base,**change))
        with pytest.raises(ValueError):
            runner.unbound(f,ids,names,"test")


def test_identity_history_fixed_and_current_only_adjustment():
    # Current adjustments from early selected decisions must not enter the out history.
    rng=np.random.default_rng(181)
    table=rng.normal(size=(2,6,len(m.source.ARMS)))
    changed=table.copy()
    changed[:,:,m.source.ARMS.index("review_direct_selected")]+=100.
    k=m.ARMS.index(m.PRIMARY)
    a,b=m.readout(table),m.readout(changed)
    np.testing.assert_array_equal(a[:,:,k],b[:,:,k])
    assert not np.array_equal(a[:,:,m.ARMS.index("review_direct_selected")],
                              b[:,:,m.ARMS.index("review_direct_selected")])
    np.testing.assert_allclose(a[:,:,k],m.readout(table[:1])[:,:,k].tolist()+m.readout(table[1:])[:,:,k].tolist())
    for mode in m.HISTORY:
        for link in m.LINKS:
            baseline=a[:,:,m.ARMS.index(mode+"_"+link+"_out")]
            for kind in m.ADJUST:
                def action(way):
                    return a[:,:,m.ARMS.index("_".join((mode,link,way,kind)))]
                np.testing.assert_allclose(action("snapshot"),action("debit")+action("credit")-baseline)
                assert (action("debit")<=baseline).all() and (action("credit")>=baseline).all()
                assert (action("veto")<=baseline).all()


def test_batched_rules_and_nominated_pair_agree(tmp_path):
    rng=np.random.default_rng(181)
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
        raw=table
        table=m.readout(raw)
        assert len(set(m.ARMS))==len(m.ARMS)==194
        if old==0:
            np.testing.assert_allclose(table[:,:,m.ARMS.index(m.PRIMARY)],table[:,:,m.ARMS.index('live_direct_selected')])
        for j in (0,n-1):
            for arm in (m.PRIMARY,"birth_uniform","review_direct_out","floor_joint_veto_member",
                        "review_difference_debit_separate","review_direct_credit_selected"):
                v=runner.verify(anchors,ref,rows[-2],fields[-2],ref.names[j],space=frontend.INPUT,arm=arm)
                assert v["margin"]==pytest.approx(table[1,j,m.ARMS.index(arm)],abs=1.e-7)
        last,old=raw,n
    with pytest.raises(ValueError):
        m.Bank.load(f,ref.names,ref.ids,[6,11],space="alternate")
    with pytest.raises(ValueError):
        runner.load(tmp_path/"anchor-6.npz",ref)
    with pytest.raises(ValueError):
        runner.verify(anchors,ref,rows[-1],fields[-1],"a",space=p.SPACE)
