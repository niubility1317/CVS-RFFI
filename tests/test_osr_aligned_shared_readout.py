import json
from pathlib import Path

import numpy as np
import pytest
from experiments.osr import aligned_shared_readout as runner,shared_readout_verifier as single
from experiments.osr import prepared_osr as fast,aligned_pagr as front,six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_version_and_roles():
    c=json.loads(Path("configs/osr_aligned_220.json").read_text())
    check_config(c)
    assert scheme(c) is runner and c["history_ref"]==runner.SOURCE
    for name in ("score_ref","pagr_ref","r88_commit","classifier_ref","scope","splits"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{name:"different"}))


def test_no_bound_predictions_in_comparison(tmp_path):
    f=tmp_path/"table.npz"
    ids=np.arange(3)
    names=tuple("ab")
    values=dict(ids=ids,names=names,split="s",space=runner.prior.SPACE,
                scores=np.zeros((3,2,len(runner.prior.ARMS))),arms=runner.prior.ARMS)
    np.savez(f,**values)
    assert runner.reference(f,ids,names,"s").shape==(3,2,2*len(single.RULES))
    for outcome in (dict(truth=ids),dict(y=ids),dict(ids=ids[::-1]),dict(names=names[::-1]),dict(space="s")):
        np.savez(f,**dict(values,**outcome))
        with pytest.raises(ValueError):
            runner.reference(f,ids,names,"s")


def test_enroll_reload_stale_and_one_packet(tmp_path):
    rng=np.random.default_rng(220)
    f=rng.normal(size=(57,front.parent.DEPTH,320)).astype("f")*.02
    for j,width in six.band.branch.w.VIEWS:
        f[:,j,width:]=0.
    raw=rng.normal(size=(57,2,256)).astype("f")
    h=front.paired(raw,rng.normal(size=raw.shape).astype("f"))
    x=np.column_stack((f[:,8:16].reshape(57,-1),raw.reshape(57,-1)))
    def readout(iq):
        assert np.array_equal(iq,raw[-1:])
        return f[-1:],h[-1:],x[-1:]
    ref,extra=front.Bank(),single.history.Bank()
    old=0
    for n in (6,11):
        sl=slice(old*5,n*5)
        names=list("abcdefghijk"[old:n])
        ids=list(range(5*old,5*n))
        ref.register(f[sl],h[sl],names,ids,space=front.INPUT,
                     params=None if old else dict(table=rng.normal(size=(4,139))*.01))
        extra.register(x[sl],names,ids,space=single.key("s",front.INPUT))
        if old:
            with pytest.raises(ValueError):
                live.verify(raw[-1],"a",space=front.INPUT)
        live=single.Endpoint(readout,fast.Prepared(ref,space=front.INPUT),extra,capsule="s",space=front.INPUT)
        ref.save_pair(tmp_path/f"base-{n}.npz",tmp_path/f"plane-{n}.npz")
        extra.save(tmp_path/f"state-{n}.npz")
        with pytest.raises(ValueError):
            single.load_pagr(tmp_path,n,readout,capsule="different")
        reloaded=single.load_pagr(tmp_path,n,readout,capsule="s")
        z=reloaded.block(f[-2:],h[-2:],x[-2:],space=front.INPUT)
        for i in (0,n-1):
            name=ref.names[i]
            a=live.base.verify(f[-1],h[-1],name,space=front.INPUT)
            assert a["margin"]==pytest.approx(z[-1,i,0],abs=1.e-8)
            for j,rule in enumerate(single.METHODS,1):
                b=reloaded.verify(raw[-1],name,method=rule,space=front.INPUT)
                assert b["margin"]==pytest.approx(z[-1,i,j],abs=1.e-8)
                assert b["output"] in (name,None)
        old=n
    for b,name,space in ((raw[-1],"unknown",front.INPUT),(raw[-1],"a","different"),(raw[-2:],"a",front.INPUT)):
        with pytest.raises(ValueError):
            reloaded.verify(b,name,space=space)
