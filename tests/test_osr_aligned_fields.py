import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr.aligned_fields import Bank, WIDTH, SPACE, ARMS, field_kernels
from experiments.osr.predict import check,take
from experiments.osr.aligned_score import low_far

C = json.loads(Path("configs/osr_aligned_126.json").read_text())
M = dict(protocol_schema="p2_min_v1",phase2_data_status="VALIDATED_ONCE",capsule_id=C["capsule"],
         split_ids=C["splits"],receiver="1-20",k=5,single_leo_observation=True,
         clean_source_runtime_access=False,query_fit_access=False,
         query_decision_policy="per_sample_all_registered_classes",
         alignment=dict(version="wisig-24-same-prefix-v2",common_delay=24,
                        upstream_removed=0,window=[24,280],fs_hz=25000000))


def test_only_aligned_blind_panel():
    check(M,C)
    for changes in [dict(alignment=None),dict(query_fit_access=True),dict(single_leo_observation=False),
                    dict(clean_source_runtime_access=True),dict(split_ids=C['splits'][1:]),
                    dict(alignment=dict(M['alignment'],window=[0,256]))]:
        with pytest.raises(ValueError):
            check(dict(M,**changes),C)
    with pytest.raises(ValueError):
        check(dict(M,capsule_id="legacy"),dict(C,capsule="legacy"))


def test_support_is_incremental():
    b=dict(ids=np.arange(5),names=np.array(["new"]),split_id=C["splits"][1],
           capsule_id=C["capsule"],iq=np.zeros((5,2,256)),y=np.full(5,6))
    with pytest.raises(ValueError):
        take(b,C,C["splits"][1],6,7,[4])
    with pytest.raises(ValueError):
        take(dict(b,truth=1),C,C["splits"][1],6,7,[])


def test_whitened_kernel_matches_direct_inverse():
    rng=np.random.default_rng(4)
    x,q=rng.normal(size=(5,4,9)),rng.normal(size=(3,9))
    r=(x-x.mean(1,keepdims=True)).reshape(-1,9)
    cov=r.T@r+np.eye(9)*(r*r).sum()/15
    root=np.linalg.cholesky(np.linalg.inv(cov))
    assert np.allclose(field_kernels(x,q,True),field_kernels(x@root,q@root,False))


def test_blind_prefix_and_claim_roundtrip(tmp_path):
    rng=np.random.default_rng(11)
    x=rng.normal(size=(8,5,WIDTH))
    q=rng.normal(size=(4,WIDTH))
    names=list("abcdefgh")
    first=Bank.register(names[:6],x[:6])
    before=first.margins(q)
    last=Bank.register(names[6:],x[6:],first)
    assert last.first_cut==first.first_cut
    assert np.allclose(first.margins(q),before)
    path=tmp_path/'state.npz'
    last.save(path)
    loaded=Bank.load(path)
    answers=loaded.margins(q)
    assert np.allclose(answers,last.margins(q))
    assert np.allclose(answers[:1],last.margins(q[:1]))
    assert np.allclose(answers[:,:,-1],answers[:,:,-2].max(1)[:,None])
    assert np.isclose(loaded.verify(q[0],"h",space=SPACE)["margin"],answers[0,7,ARMS.index("within_local")])
    with pytest.raises(ValueError):
        loaded.verify(q[0],"h",space="old")
    with pytest.raises(ValueError):
        Bank.register(["a"],x[:1],first)


def test_fixed_budget_preserves_ties():
    assert low_far(np.array([0,1,1]),1,np.array([True,False,False]),np.array([1.,1.,0.]))==0
