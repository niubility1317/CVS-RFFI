import numpy as np
import pytest
from experiments.osr.joint_predict import paired_margin
from experiments.osr.r20_gate import Gate,decide,ARMS,r20
from experiments.pamf_phase2_practical.milkr.source_bridge import BLOCKS,DIMS


def test_gate_lattice_and_r06_identity(tmp_path):
    rng = np.random.default_rng(411)
    cal = np.r_[np.zeros(5),np.ones(5),np.zeros(5),-.2,0.,-.5]
    before = rng.normal(size=30)
    agree = rng.random(30)>.5
    scores = decide(cal,rng.normal(size=(30,5)),before,agree)
    np.testing.assert_array_equal(before,scores[:,0])
    assert np.all(scores[:,ARMS.index('rescue')]>=before)
    assert np.all(scores[:,ARMS.index('veto')]<=before)
    assert np.array_equal(scores[~agree,-2]>=0,before[~agree]>=0)
    p=tmp_path/'ref.npz'
    np.savez(p,arms=['joint_guard'],ids=['a','b'],score=np.ones((2,1)),split='one')
    with pytest.raises(ValueError):
        paired_margin(p,['b','a'],'one')


def test_registered_r20_gate_matches_single_api(tmp_path):
    rng = np.random.default_rng(809)
    rule=dict(config=['signature_identity','all',.5,'single'],ridge=.001,ridge_reference_classes=6,
              prior_weight=.5,fusion_policy='rf_distance_margin_half_v1',confidence_rule='support_balanced_ridge_v1',
              orbit_ensemble_weight=.5,support_residual_strengths=[0,.25,.5,.75,1],K1_residual_strength=1.)
    def features(n):
        x = {}
        for prefix in ('','C4_','BASE_','BASE_C4_'):
            for k,d in zip(BLOCKS[:5],DIMS):
                x[prefix+k] = rng.normal(size=(n,d))
            x[prefix+'sig_views'] = rng.normal(size=(n,336))
        x['teacher_probs'] = rng.dirichlet(np.ones(6),n)
        return x
    chain=[]
    for start,n in [(0,6),(6,11)]:
        step = r20.Step.register([str(i) for i in range(n)],features((n-start)*5),
            np.repeat(np.arange(start,n),5),[str(i) for i in range(start*5,n*5)],'S0Q0',str(n),rule,chain)
        gate = Gate.register(step)
        step.save(tmp_path/f'{n}.npz')
        chain.append(r20.Step.load(tmp_path/f'{n}.npz',chain))
        gate.save(tmp_path/f'g{n}.npz')
        gate = Gate.load(tmp_path/f'g{n}.npz')
        f = features(3)
        p,s,*_ = gate.evaluate(chain,f,[-.2,.5,1.])
        one = {k:v[:1] for k,v in f.items()}
        assert gate.verify_one(chain,one,-.2)['candidate']==p[0].argmax()
        np.testing.assert_allclose(r20.predict_one(chain,one)['scores'],p[0],atol=1e-7)
        assert s[0,0]==-.2
    with pytest.raises(ValueError):
        gate.evaluate(chain[:1],f,[0.]*3)
