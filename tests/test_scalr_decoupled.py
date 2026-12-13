import numpy as np
import pytest
from experiments.pamf_phase2_practical.milkr import scalr_decoupled as m
from experiments.pamf_phase2_practical import scalr_stability_pilot as runner
from tests.test_milkr_adaptive_residual import fixed, example
from tests.test_scalr_incremental import take


def test_protection_budget_and_identity_veto():
    rng = np.random.default_rng(490)
    for gap in (np.full(40,-.1),np.zeros(10),rng.normal(size=120)):
        for strength in (np.ones(len(gap)),rng.random(len(gap)),np.zeros(len(gap))):
            step,a = m.budget(gap,strength)
            assert 0<=step<=1 and a['soft']<=1.+1e-9 and a['crossings']<=1
            assert np.all(gap+step*strength>=gap)
    x = np.zeros((3,11))
    x[:,0]=1
    b=x[:,:6].copy()
    b[1,1]=2
    w=x.copy()
    w[2,2]=3
    np.testing.assert_array_equal(m._evidence(x,w,b,(1,1,1,1)),[1,0,0])


def test_rank_boundary_separation_and_streaming():
    f = example(1234,80)
    y = np.repeat(np.arange(16),5)
    ids = np.array([f'p{i}' for i in range(80)])
    def train(a,b,prev=None,base=None):
        s=slice(a*5,b*5)
        return m.fit(take(f,s),None,f['teacher_probs'][s],y[s],ids[s],
                     dict(fixed(),ridge=.001),prev,base)
    base = train(0,6)
    q = example(886,40)
    old = base.evaluate(q,None,None)['B_R']
    prev = train(6,11,base,base)
    state = train(11,16,prev,base)
    out = state.evaluate(q,None,None)
    np.testing.assert_array_equal(base.evaluate(q,None,None)['B_R'],old)
    assert set(out)==set(m.arms(5,10))
    bank = state.head.evaluate(q)
    for key,z in [('RRR',bank['reference']),('WWW',bank['whiten'])]:
        np.testing.assert_allclose(out[key],z-z[:,6:].max(1,keepdims=True),atol=1e-11)
    one = state.evaluate(take(q,[19]),None,None)
    for key,(gate,l,r) in m.FACTORS.items():
        np.testing.assert_allclose(one[key][0],out[key][19],atol=1e-10)
        for other,(g,a,b) in m.FACTORS.items():
            if gate==g:
                np.testing.assert_allclose(m._gap(out[key]),m._gap(out[other]),atol=1e-11)
            for cols,same in [(slice(0,6),l==a),(slice(6,None),r==b)]:
                if same:
                    np.testing.assert_allclose(m._center(out[key][:,cols]),
                                               m._center(out[other][:,cols]),atol=1e-11)
    assert np.all(m._gap(out['full'])>=m._gap(out['URP'])-1e-12)
    assert np.all(m._gap(out['uncapped'])>=m._gap(out['full'])-1e-12)
    assert not state.audit['query_fit']
    ids[55]=ids[0]
    with pytest.raises(ValueError,match='Repeated'):
        train(11,16,prev,base)
    with pytest.raises(ValueError,match='Wrong old-head'):
        m.fit(take(f,slice(30)),None,f['teacher_probs'][1:31],y[:30],ids[:30],fixed())


def test_pilot_matrix_and_barrier(tmp_path):
    cfg = runner.read(runner.DECOUPLED)
    units = runner.units(cfg)
    assert cfg['input_path']=='S0Q0' and len(units)==9
    keys=[runner.suite.expected(runner.local(cfg,p),rx) for p,rx in units]
    assert {len(x) for x in keys}=={62} and len(set.union(*keys))==558
    with pytest.raises(FileNotFoundError):
        runner.verify(cfg,tmp_path)
    with pytest.raises(ValueError):
        m.arms(1,5)
