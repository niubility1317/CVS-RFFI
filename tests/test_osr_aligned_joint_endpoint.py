import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from experiments.osr import joint_endpoint_verifier as api,aligned_joint_endpoint as runner
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_config_selects_joint_binding_and_published_r88():
    c=json.loads(Path("configs/osr_aligned_230.json").read_text())
    check_config(c)
    assert scheme(c) is runner and c["endpoint_ref"]==api.REFERENCE
    for key in ("r88_commit","classifier_ref","pagr_ref","scope","splits","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"different"}))
    with pytest.raises(ValueError):
        api.published(".",dict(c,r88_run="new"))


def test_direct_prediction_reads_one_packet_and_preserves_name_and_veto():
    seen=[]
    def joint(x):
        seen.append(x)
        return x[:,0],x[:,1],x,dict(observed_iq=x,z=x[:,0])
    def verify(f,h,x,name,*,space,method):
        assert name=="b" and space=="front" and method=="paired"
        assert np.array_equal(x,seen[-1]) and np.array_equal(h,x[:,1])
        return dict(candidate=name,output=None,accepted=False)
    head=SimpleNamespace(names=("a","b"),ids=tuple(range(10)),features=dict(z=None),path="S0Q0")
    osr=SimpleNamespace(names=head.names,ids=head.ids,space="front",verify_readout=verify)
    claimant=SimpleNamespace(methods=[head],readout="neighbor",predict_one=lambda x:dict(winner="b"))
    system=api.System(joint,claimant,osr,space="front")
    q=np.random.default_rng(2).normal(size=(2,256)).astype("f")
    assert system.predict_one(q)==dict(candidate="b",output=None,accepted=False)
    assert len(seen)==1 and np.array_equal(seen[0],q[None])
    with pytest.raises(ValueError):
        system.predict_one(q[None])
    head.names=("b","a")
    with pytest.raises(ValueError):
        api.System(joint,claimant,osr,space="front")


def test_unbound_controls_have_no_prediction_or_truth(tmp_path):
    f=tmp_path/"blind.npz"
    names=("a","b")
    ids=np.arange(3)
    payload=dict(ids=ids,names=names,arms=runner.ARMS,scores=np.ones((3,2,len(runner.ARMS))),
                 space=runner.previous.SPACE,split="s")
    np.savez(f,**payload)
    np.testing.assert_array_equal(runner.frozen_controls(f,names,ids,"s"),payload["scores"])
    for params in (dict(y=ids),dict(truth=ids),dict(names=names[::-1]),dict(ids=ids[::-1]),dict(space="other")):
        np.savez(f,**dict(payload,**params))
        with pytest.raises(ValueError):
            runner.frozen_controls(f,names,ids,"s")
