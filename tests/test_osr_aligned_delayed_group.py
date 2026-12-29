import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_delayed_group as runner,delayed_group_verifier as m
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_causal_revision_once_and_agreement_with_birth_snapshot_and_current_history():
    r=np.random.default_rng(243)
    data,ref={},[]
    prior=previous=None
    for i,n in enumerate(m.BIRTH):
        x=r.normal(size=(7,n,6))
        data[n]=x
        history=m.normalizer(ref)
        table,current=m.step(x,history,prior)
        previous,_=m.transport.step(x,history[:,:5],previous)
        np.testing.assert_allclose(table[:,:,8],previous[:,:,0])
        if i>1:
            m0=m.PREV[i-1]
            np.testing.assert_array_equal(table[:,:m0],prior[:,:m0])
        if i==0:
            np.testing.assert_array_equal(table[:,:,0],0.)
        out=m.fuse(np.ones((7,n))*.4,table,current)
        for size in data:
            j=size-1
            result=m.verify_one(.4,data[size][-1],history,name=j,names=list(range(size)),registered_at=size)
            assert result["margin"]==pytest.approx(out[-1,j,0])
        if n<26:
            k=50 if n==16 else 25
            ref.append(m.arrival(r.normal(size=(k,n,6)),r.integers(0,n,k)))
        prior=table
    cfg=json.loads(Path("configs/osr_aligned_243.json").read_text())
    check_config(cfg)
    assert scheme(cfg) is runner


def test_no_proposals_into_batch_keeps_its_prior_and_newer_arrivals_are_irrelevant():
    r=np.random.default_rng(12)
    h=m.arrival(r.normal(size=(25,6,6)),np.arange(25)%6)
    g=m.arrival(r.normal(size=(25,11,6)),np.arange(25)%6)
    z=m.arrival(r.normal(size=(50,16,6)),np.arange(50)%16)
    a,_,c,k=m.correction(np.concatenate((h,g)),11)
    assert k==0 and a==pytest.approx(c)
    assert m.correction(np.concatenate((h,g,z)),11)[0]==pytest.approx(a)
    with pytest.raises(ValueError):
        m.correction(h,11)
