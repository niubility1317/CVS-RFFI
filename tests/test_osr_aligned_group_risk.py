from itertools import combinations
import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_group_risk as runner,group_risk_verifier as m
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_conditional_group_mass_equals_average_of_all_subsets_with_the_winner():
    r=np.random.default_rng(460)
    x=r.normal(size=(20,6,6))
    winner=r.integers(0,6,len(x))
    t=m.arrival(x,winner)
    mass=np.exp(m.components(x)[1])
    for width in (2,4,5):
        expected=np.array([np.mean([mass[i,list(g)].mean() for g in combinations(range(6),width)
                                    if winner[i] in g]) for i in range(len(x))])
        np.testing.assert_allclose(np.exp(m.log_group(t[:,0],t[:,1],width)),expected,atol=1.e-10)
        assert np.exp(m.correction(t,width)[0])==pytest.approx(expected.mean())
    with pytest.raises(ValueError):
        m.arrival(x,winner+7)


def test_winners_only_affect_the_conditional_offset_and_original_score_is_reproducible():
    r=np.random.default_rng(30)
    x=r.normal(size=(25,6,6))
    ref=m.arrival(x,x[:,:,0].argmax(1))
    alternative=m.arrival(x,x[:,:,0].argmin(1))
    q=r.normal(size=(9,11,6))
    first=m.part(q,ref,6,11)
    second=m.part(q,alternative,6,11)
    np.testing.assert_allclose(first[:,:,4:],second[:,:,4:])
    assert np.all(first[:,:,0]<second[:,:,0])
    old=m.original.evidence(q)[0][:,0]
    np.testing.assert_allclose(first[:,0,5],old-np.log(np.exp(ref[:,-1]).mean()))


def test_single_name_and_frozen_batch_agree():
    r=np.random.default_rng(62)
    history=[]
    table=None
    for n in m.BIRTH:
        x=r.normal(size=(7,n,6))
        ref=m.normalizer(history)
        table,now=m.step(x,ref,table)
        y=m.fuse(np.ones((7,n))*.25,table,now)
        result=m.verify_one(.25,x[-1],ref,name=n-1,names=list(range(n)),registered_at=n)
        assert y[-1,-1,0]==pytest.approx(result["margin"])
        k=50 if n==16 else 25
        if n<26:
            history.append(m.arrival(r.normal(size=(k,n,6)),r.integers(0,n,k)))
    cfg=json.loads(Path("configs/osr_aligned_241.json").read_text())
    check_config(cfg)
    assert scheme(cfg) is runner
