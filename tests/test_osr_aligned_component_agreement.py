import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_component_agreement as runner,component_agreement_verifier as m
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_vote_mass_average_under_independent_shift_and_common_label_permutation():
    r=np.random.default_rng(714)
    a=r.normal(size=(5,11,6))
    u,v=m.evidence(a)
    z=a*r.uniform(.1,2.,size=(5,1,6))+r.normal(size=(5,1,6))
    perm=r.permutation(11)
    t,w=m.evidence(z[:,perm])
    np.testing.assert_allclose(u,t,atol=1.e-12)
    np.testing.assert_allclose(v[:,perm],w,atol=1.e-12)
    draws=[]
    for i in range(11):
        x=a.copy()
        x[:,:,2]=np.roll(a[:,:,2],i,axis=1)
        draws.append(m.evidence(x)[0][:,0])
    np.testing.assert_allclose(np.exp(draws).mean(0),1.,atol=1.e-12)
    np.testing.assert_allclose(m.evidence(np.ones_like(a))[0],0.,atol=1.e-12)


def test_normalization_prefix_single_and_cross_frontends():
    r=np.random.default_rng(328)
    past=None
    history=[]
    names=tuple(map(str,range(26)))
    for n in m.BIRTH:
        x=r.normal(size=(7,n,6))
        mu=m.normalizer(history)
        old=past
        past,now=m.step(x,mu,past)
        if old is not None:
            np.testing.assert_array_equal(past[:,:old.shape[1]],old)
            np.testing.assert_allclose(np.exp(np.concatenate(history)-mu).mean(0),1.,atol=1.e-12)
        history.append(m.evidence(x)[0])
        table=r.normal(size=(7,n,len(runner.original.ARMS)))
        result=runner.fused(table,past,now)
        assert result.shape==(7,n,len(runner.ARMS))
        for pre in ("","dura_"):
            val=table[-1,-1,runner.original.ARMS.index(pre+"locked_history_paired")]
            y=m.verify_one(val,x[-1],mu,name=names[n-1],names=names[:n],registered_at=n)
            assert y["margin"]==pytest.approx(result[-1,-1,runner.ARMS.index(pre+runner.PRIMARY)])
    with pytest.raises(ValueError):
        m.verify_one(.3,x[-1],mu,name=names[0],names=names,registered_at=26)
    with pytest.raises(ValueError):
        m.step(x,mu,None)


def test_fresh_binding_and_excluded_views():
    cfg=json.loads(Path("configs/osr_aligned_238.json").read_text())
    check_config(cfg)
    assert scheme(cfg) is runner
    with pytest.raises(ValueError):
        check_config(dict(cfg,classifier_ref="mismatch"))
    with pytest.raises(ValueError):
        check_config(dict(cfg,paired_clean=True))
