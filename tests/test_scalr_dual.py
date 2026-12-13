import numpy as np
import pytest
from experiments.pamf_phase2_practical.milkr import scalr_dual as m
from experiments.pamf_phase2_practical import scalr_stability_pilot as runner
from experiments.pamf_phase2_practical.scalr_stability_readout import validity_rows
from tests.test_milkr_adaptive_residual import example, fixed
from tests.test_scalr_incremental import take


def test_conditional_pairs_mask_and_offset():
    rng = np.random.default_rng(411)
    x, gap = rng.normal(size=(40,9)), rng.normal(size=40)
    x[:, 0] = 1.
    old = np.arange(len(x)) < 20
    valid = np.arange(len(x)) % 3 != 0
    fit = lambda t: m.conditional(x,gap,old,valid,5,t)
    np.testing.assert_allclose(fit(0.),m.r.residual(x,gap,old,valid,5,(1,0,0))[:5])
    assert fit(1.)[0] == 0.
    expected = fit(.5)
    gap[~valid] *= -10
    x[~valid] *= -100
    np.testing.assert_allclose(fit(.5),expected)
    np.testing.assert_allclose(m.conditional(x,gap,old,old,5,1.),0.)
    z = np.ones((40,12))
    for truth in (np.zeros(40,bool), np.ones(40,bool)):
        p = m.validity(z,truth,5).probability(z)
        assert np.all((0<p)&(p<1))


def test_directional_harm_limits_and_abstention():
    old = np.arange(55)<30
    gap = np.where(old, .02, -.02)
    credit = np.linspace(.01,.11,len(gap))
    limits = m.thresholds(credit,gap,old,np.ones_like(old),5)
    out = m.choose(gap,-gap,credit,limits,np.zeros_like(old))
    assert np.all(out[old]==gap[old]) and (out[~old]>0).sum()==1
    assert np.all(m.benefit(gap,-2*gap,0.,5)<0)
    assert np.all(m.benefit(gap,-2*gap,1.,5)>0)
    np.testing.assert_array_equal(m.choose(gap,-gap,credit,limits,np.ones_like(old)),gap)


def test_fixed_winners_controls_and_batch_independence():
    f,q = example(271,130), example(175,83)
    y = np.repeat(np.arange(26),5)
    ids = np.array([f'p{j}' for j in range(len(y))])
    last = anchor = prior = start = None
    for lo,hi in ((0,6),(6,11),(11,16),(16,26)):
        s = slice(lo*5,hi*5)
        args = take(f,s), None, f['teacher_probs'][s], y[s], ids[s], dict(fixed(),ridge=.001)
        last = m.fit(*args,last,anchor)
        prior = m.r.fit(*args,prior,start)
        if lo==0:
            anchor,start=last,prior
            continue
        v,p = last.decisions(q)
        single,one = last.decisions(take(q,[13]))
        np.testing.assert_allclose(p[13],one[0],atol=1e-10)
        assert set(v)==set(m.arms(5,hi-6))
        ref = prior.evaluate(q,None,None)
        for name in ('parallel','protect','actionable','r16'):
            np.testing.assert_allclose(v[name],ref['full' if name=='r16' else name])
        for name,value in v.items():
            np.testing.assert_allclose(value[13],single[name][0],atol=1e-10)
            for region in (slice(0,6),slice(6,None)):
                np.testing.assert_array_equal(value[:,region].argmax(1),v['parallel'][:,region].argmax(1))
        changed = lambda key: v[key].argmax(1)!=v['parallel'].argmax(1)
        assert not (changed('full')&~changed('dual')).any()
        assert not (changed('dual')&~changed('uncertain')).any()
        protected = last.decision.fragile[v['parallel'][:,:6].argmax(1)]
        assert not (protected&(v['parallel'].argmax(1)<6)&changed('full')).any()


def test_protocol_and_postscore_invalid_probability(tmp_path):
    for i,config in runner.DUAL.items():
        cfg=runner.read(config)
        jobs=[runner.suite.expected(runner.local(cfg,p),rx) for p,rx in runner.units(cfg)]
        assert cfg['input_path']=='S0Q0' and cfg['seed']==2026092700+i
        assert len(set.union(*jobs))==441
        with pytest.raises(FileNotFoundError):
            runner.verify(cfg,tmp_path)
    with pytest.raises(ValueError,match='K=5'):
        m.arms(1,5)
    with pytest.raises(ValueError,match='probabilities'):
        validity_rows('P01','1-1',5,np.arange(3),{},np.arange(3),np.arange(3)+6,
                      np.array([.4,.5,np.nan]),.5)
