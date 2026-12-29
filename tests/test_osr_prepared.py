import numpy as np
import pytest
import json
from pathlib import Path
from experiments.osr import aligned_transient as runner, transient_verifier as m, six_response as six
from experiments.osr import prepared_osr as fast, aligned_pagr as frontend
from experiments.osr import aligned_prepared as entry
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_benchmark_configuration_does_not_mix_registered_sources():
    cfg=json.loads(Path("configs/osr_aligned_182.json").read_text())
    check_config(cfg)
    assert scheme(cfg) is entry and entry.PRIMARY==fast.LOCKED
    for k in ("score_ref","pagr_ref","dura_ref","dura_plane","scope","recovery_run",
              "input_path","classifier_ref","aligned_run","r88_commit","splits"):
        with pytest.raises(ValueError):
            check_config(dict(cfg,**{k:"other"}))


def test_benchmark_reference_unbound_only(tmp_path):
    file=tmp_path/"blind.npz"
    ids=np.array(["q1","q2"])
    names=("a","b","c")
    x=dict(ids=ids,names=names,split="s",scores=np.zeros((2,3,len(runner.ARMS))),
           arms=runner.ARMS,space=runner.SPACE)
    np.savez(file,**x)
    assert entry.frozen(file,ids,names,"s").shape==(2,3,6)
    for other in (dict(y=ids),dict(truth=ids),dict(ids=ids[::-1]),dict(names=names[::-1]),
                  dict(space="other"),dict(scores=x["scores"][:1])):
        np.savez(file,**dict(x,**other))
        with pytest.raises(ValueError):
            entry.frozen(file,ids,names,"s")


def test_kernel_factorization():
    rng=np.random.default_rng(1811)
    x=rng.normal(size=(55,six.DEPTH,320)).astype("f")
    q=rng.normal(size=(3,six.DEPTH,320)).astype("f")
    q[0]=0.
    cross,diag=fast.kernels(q,fast.features(x))
    for n in (6,11):
        g,d=six.grams(q,x[:5*n])
        np.testing.assert_allclose(cross[:,:,:5*n],g,atol=1.e-12)
        np.testing.assert_allclose(diag,d,atol=1.e-12)


def test_default_and_current_correction_per_prefix(tmp_path):
    rng=np.random.default_rng(180)
    rows=rng.normal(size=(58,frontend.parent.DEPTH,320)).astype("f")*.02
    for j,width in six.band.branch.w.VIEWS:
        rows[:,j,width:]=0.
    fields=frontend.paired(rng.normal(size=(58,2,256)),rng.normal(size=(58,2,256)))
    bank=m.Bank()
    ref=frontend.Bank()
    history=None
    old=0
    for n in (6,11):
        sl=slice(5*old,5*n)
        ref.register(rows[sl],fields[sl],list("abcdefghijk"[old:n]),list(range(5*old,5*n)),
                     space=frontend.INPUT,params=None if old else dict(table=rng.normal(size=(4,139))*.01))
        bank.bind_support(ref)
        bank.register(ref.stages[-1][0].gate.gram,ref.names,ref.ids,space=ref.space,
                      proposals=rng.integers(old,size=5*(n-old)) if old else None)
        if old:
            with pytest.raises(ValueError):
                prepared.verify(rows[-1],fields[-1],ref.names[0],space=frontend.INPUT)
        for arm in (fast.LOCKED,fast.OUT,fast.TRANSIENT):
            prepared=fast.Prepared(ref,None if arm==fast.LOCKED else bank,space=frontend.INPUT,arm=arm)
            for i,name in enumerate((ref.names[0],ref.names[-1])):
                expected=runner.verify(bank,ref,rows[-1-i],fields[-1-i],name,space=frontend.INPUT,arm=arm)
                v=prepared.verify(rows[-1-i],fields[-1-i],name,space=frontend.INPUT)
                assert v['margin']==pytest.approx(expected['margin'],abs=1.e-9,rel=1.e-10)
                assert v['output']==expected['output']
        _,controls,z,_=list(frontend.choices(ref,rows[-3:],fields[-3:]))[-1]
        history=runner.paired.step(bank,len(bank.sizes)-1,z,
              controls[:,:,[frontend.ARMS.index(k) for k in m.base.REFERENCE]],history,m,probe=rows[-3:,:16])
        original=m.readout(history)[:,:,[m.ARMS.index(k) for k in (fast.LOCKED,fast.OUT,fast.TRANSIENT)]]
        computed=prepared.all_scores(rows[-3:],fields[-3:],space=frontend.INPUT)
        np.testing.assert_allclose(computed,original,atol=1.e-8,rtol=1.e-10)
        np.testing.assert_allclose(computed[1:2],prepared.all_scores(rows[-2:-1],fields[-2:-1],space=frontend.INPUT),
                                   atol=1.e-9,rtol=1.e-10)
        old=n
    with pytest.raises(ValueError):
        prepared.verify(rows[-1],fields[-1],ref.names[-1],space=frontend.parent.SPACE)
    with pytest.raises(ValueError):
        fast.Prepared(ref,None,space=frontend.INPUT,arm=fast.TRANSIENT)
    with pytest.raises(ValueError):
        prepared.verify(rows[-1],fields[-1],"z",space=frontend.INPUT)
    with pytest.raises(ValueError):
        prepared.verify(rows[-1]*np.nan,fields[-1],"a",space=frontend.INPUT)
    ref.stages[0][0].gate.x[0,0,0,0]+=1.
    with pytest.raises(ValueError):
        fast.Prepared(ref,bank,space=frontend.INPUT,arm=fast.OUT)
