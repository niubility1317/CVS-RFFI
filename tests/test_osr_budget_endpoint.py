from types import SimpleNamespace
import numpy as np
import pytest
from experiments.osr.budget_endpoint import Verifier,System
from experiments.osr.budget_temporal import Snapshot


def dummy(snap,v):
    def score(bundle,native,field):
        a=np.broadcast_to(v[None,:,None],(len(bundle[0]),len(v),2))
        return a.copy()
    return SimpleNamespace(snapshot=snap,score=score)


def test_new_witness_cannot_reopen_old_name_and_does_not_rewrite_proposal():
    model=Verifier()
    s=Snapshot((),(),()).extend(range(6),range(120))
    model.append(dummy(s,-np.ones(6)))
    packet=np.random.default_rng(0).normal(size=(1,2,256))
    assert not model.verify_one(packet,(packet,),(packet,))['accepted']
    next_s=s.extend([6,7],range(120,160))
    with pytest.raises(ValueError):
        model.append(dummy(s,np.ones(6)))
    model.append(dummy(next_s,np.r_[np.ones(6)*5,2,-1]))
    pred=model.verify_one(packet,(packet,),(packet,))
    assert pred==dict(margin=2.,accepted=True,witness=6)
    with pytest.raises(ValueError):
        System(None,model,SimpleNamespace(registration=s))
    with pytest.raises(ValueError):
        model.verify_one(np.repeat(packet,2,axis=0),(packet,),(packet,))
