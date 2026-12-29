import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_pagr as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pgt2_development_and_no_dura_cache():
    c=json.loads(Path("configs/osr_aligned_160.json").read_text())
    check_config(c)
    assert scheme(c) is m and m.PRIMARY=="locked_clipped"
    for key in ("scope","recipe","recovery","recovery_run","recovery_code","member_ref",
                "classifier_ref","aligned_run","splits","evidence_ref","reference_run",
                "input_path","axis_ref","pair_seed","r88_commit","source_bank"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_incremental_pagr_roundtrip_and_batch_equivalence(tmp_path):
    rng=np.random.default_rng(160)
    p=m.parent
    rows=rng.normal(size=(58,p.DEPTH,320)).astype('f')*.02
    for j,width in six.band.branch.w.VIEWS:
        rows[:,j,width:]=0.
    fields=m.paired(rng.normal(size=(58,2,256)),rng.normal(size=(58,2,256)))
    seq=m.Bank()
    previous=0
    for n in (6,11):
        selection=slice(5*previous,5*n)
        args=rows[selection],fields[selection],list("abcdefghijk"[previous:n]),list(range(5*previous,5*n))
        with pytest.raises(ValueError):
            seq.register(*args,space=p.SPACE)
        seq.register(*args,params=dict(table=rng.normal(size=(4,139))*.01) if not previous else None,
                     space=m.INPUT)
        file,plane=tmp_path/f"state-{n}.npz",tmp_path/f"plane-{n}.npz"
        seq.save_pair(file,plane)
        with pytest.raises(ValueError):
            p.Membership.load(plane)
        seq=m.Bank.load(file,plane)
        previous=n
    batch=list(m.choices(seq,rows[-3:],fields[-3:]))
    single=list(m.choices(seq,rows[-2:-1],fields[-2:-1]))
    for (n,x,z,_),(_,y,_,_) in zip(batch,single,strict=True):
        assert x.shape==(3,n,len(m.ARMS)) and z.shape==(3,6,n)
        np.testing.assert_allclose(x[1],y[0],atol=1.e-7)
        stage=m.Bank.load(tmp_path/f"state-{n}.npz",tmp_path/f"plane-{n}.npz")
        for j in (0,n-1):
            for arm in (m.PRIMARY,"locked_joint","locked_profile","locked_diagonal"):
                v=stage.verify_claim(rows[-2],fields[-2],seq.names[j],space=m.INPUT,arm=arm)
                assert v["margin"]==pytest.approx(x[1,j,m.ARMS.index(arm)],abs=1.e-7)
    with pytest.raises(ValueError):
        m.Bank.load(tmp_path/"state-11.npz",tmp_path/"plane-6.npz")
    with pytest.raises(ValueError):
        seq.verify_claim(rows[-2],fields[-2],seq.names[0],space=p.SPACE)
