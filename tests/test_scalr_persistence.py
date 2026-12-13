import numpy as np
import pytest
from experiments.pamf_phase2_practical.milkr import scalr_persistence as m
from experiments.pamf_phase2_practical import scalr_stability_pilot as runner
from tests.test_milkr_adaptive_residual import example,fixed
from tests.test_scalr_incremental import take


def test_sparse_pair_borrowing_and_no_double_count():
    y=np.array([0,1,6,7])
    left=np.eye(6)[[0,0,0,0]]
    right=np.eye(2)[[0,0,0,0]]
    p=np.full((4,3),1/3.)
    exact,pooled=m._pair_terms(left,right,y,p,5)
    np.testing.assert_array_equal(exact,0.)
    np.testing.assert_array_equal(pooled,0.)
    left[0]=np.eye(6)[1]
    exact,pooled=m._pair_terms(left,right,y,p,5)
    assert exact[0,0]>0 and pooled[0,0]==pytest.approx(exact[0,0])
    assert exact[0,1]==0 and pooled[0,1]>0
    assert pooled[2,1]==0


def test_incremental_controls_history_and_query_independence():
    f=example(274,80)
    y=np.repeat(np.arange(16),5)
    ids=np.array([f'p{x}' for x in range(len(y))])
    def train(a,b,prev=None,anchor=None):
        part=slice(a*5,b*5)
        return m.fit(take(f,part),None,f['teacher_probs'][part],y[part],ids[part],
                     dict(fixed(),ridge=.001),prev,anchor)
    b=train(0,6)
    c=train(6,11,b,b)
    q=example(720,173)
    first=c.evaluate(q,None,None)
    last=train(11,16,c,b)
    assert last.previous is c.core
    assert c.previous is b.core
    np.testing.assert_array_equal(first['full'],c.evaluate(q,None,None)['full'])
    for model in (c,last):
        out=model.evaluate(q,None,None)
        one=model.evaluate(take(q,[41]),None,None)
        controls=model.core.evaluate(q,None,None)
        assert set(out)==set(m.ARMS)
        for key,z in out.items():
            np.testing.assert_allclose(one[key][0],z[41],atol=1e-10)
        for key in ('URP','guard','stage_veto','r11','both_rank','rank_gate','r12'):
            np.testing.assert_allclose(out[key],controls['full' if key=='r12' else key],atol=1e-10)
        def old(name):
            return out[name].argmax(1)<6
        for name in (*m.FACTORS,'parallel','direct_pair','fold_vote'):
            assert np.all(old('r11')<=old(name)) and np.all(old(name)<=old('both_rank'))
            for sl in [slice(None,6),slice(6,None)]:
                np.testing.assert_array_equal(out[name][:,sl].argmax(1),out['both_rank'][:,sl].argmax(1))
        for a,z in [('joint','rx'),('joint','history'),('pair','full'),
                    ('rx_pair','full'),('pair_history','full')]:
            assert np.all(old(a)<=old(z))
    ids[55]=ids[0]
    with pytest.raises(ValueError,match='Repeated'):
        train(11,16,c,b)


def test_all_receivers_and_raw_score_barrier(tmp_path):
    cfg=runner.read(runner.PERSISTENCE)
    keys=[runner.suite.expected(runner.local(cfg,p),rx) for p,rx in runner.units(cfg)]
    assert cfg['input_path']=='S0Q0' and len(keys)==9 and len(set.union(*keys))==495
    with pytest.raises(FileNotFoundError):
        runner.verify(cfg,tmp_path)
    with pytest.raises(ValueError,match='K=5'):
        m.arms(1,5)
