import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_nomination as runner, nomination_verifier as m, six_response as six
from experiments.osr import aligned_pagr as frontend
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pgt2_development_and_no_dura_cache():
    c=json.loads(Path("configs/osr_aligned_163.json").read_text())
    check_config(c)
    assert scheme(c) is runner and m.PRIMARY=="birth_uniform"
    for key in ("dura_ref","dura_plane","pagr_ref","scope","recipe","recovery","recovery_run","recovery_code","member_ref",
                "classifier_ref","aligned_run","splits","evidence_ref","reference_run",
                "input_path","axis_ref","pair_seed","r88_commit","source_bank"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_population_and_selection_decomposition():
    rng=np.random.default_rng(163)
    x=rng.normal(size=(100,6))
    votes=(x.mean(1)>0).astype(float)
    hard=rng.normal(.15,.5,size=(22,6))
    uniform=rng.normal(-.1,.8,size=(110,6))
    weights,stats=m.fit_directions(x,votes,hard,uniform)
    for a,b in zip(m.population(x,votes),m.population(x[votes>0]),strict=True):
        np.testing.assert_allclose(a,b,atol=1.e-10)
    pooled=.5*(np.cov(x.T,bias=True)+np.cov(hard.T,bias=True))
    gap=x.mean(0)-uniform.mean(0)
    col=lambda name:weights[2:,m.MODES.index(name)]
    np.testing.assert_allclose(col("change_mean"),np.linalg.solve(pooled,gap))
    np.testing.assert_allclose(col("uniform"),col("native_uniform"))
    np.testing.assert_allclose(np.ones(6)@pooled@col("winner_contrast"),0.,atol=1.e-10)
    assert stats['genuine_top']==votes.mean()
    with pytest.raises(ValueError):
        m.population(x,np.zeros(len(votes)))


def test_held_out_device_has_equal_total_mass_and_reproduces_winner():
    rng=np.random.default_rng(163)
    a=rng.normal(size=(6,30,38))
    K=a@a.swapaxes(1,2)
    x,v,h,u=m.observations(K,0)
    assert len(x)==len(u)==150 and len(h)==30
    np.testing.assert_allclose(u.mean(1).reshape(30,5).max(1),h.mean(1),atol=1.e-10)
    from experiments.osr import assignment_verifier as before
    prior,_=before.calibrate(K,0)
    new,_=m.fit_directions(x,v,h,u)
    probe=rng.uniform(-.5,.5,size=(4,6,6))
    pi=m.base.precision(m.base.band_span.fit(K,5))
    old=before.Bank.evidence(probe,pi,0,prior)
    now=m.Bank.evidence(probe,None,0,new)
    for key,ref in (("winning_lr","six_lr"),("direct","direct")):
        np.testing.assert_allclose(now[:,:,m.MODES.index(key)],old[:,:,before.MODES.index(ref)],atol=1.e-8)


def test_batched_rules_and_nominated_pair_agree(tmp_path):
    rng=np.random.default_rng(163)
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
            for arm in (m.PRIMARY,"birth_direct","always_matched","old_diag_winner"):
                v=runner.verify(anchors,ref,rows[-2],fields[-2],ref.names[j],space=frontend.INPUT,arm=arm)
                assert v["margin"]==pytest.approx(table[1,j,m.ARMS.index(arm)],abs=1.e-7)
        last,old=table,n
    with pytest.raises(ValueError):
        m.Bank.load(f,ref.names,ref.ids,[6,11],space="alternate")
    with pytest.raises(ValueError):
        runner.load(tmp_path/"anchor-6.npz",ref)
    with pytest.raises(ValueError):
        runner.verify(anchors,ref,rows[-1],fields[-1],"a",space=p.SPACE)
