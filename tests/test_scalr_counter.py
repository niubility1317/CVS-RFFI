import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_stability_pilot as runner
from experiments.pamf_phase2_practical.milkr import scalr_counter as m
from tests.test_milkr_adaptive_residual import fixed,example
from tests.test_scalr_incremental import take


def test_local_distance_uses_two_physical_neighbors_without_self_radius():
    f = example(831,30)
    y = np.repeat(np.arange(6),5)
    ids = np.arange(len(y))
    ref = m.ridge.fit_B(f,y,ids,fixed=dict(fixed(),ridge=.001))
    nbr = m.neighborhood(ref)
    _,_,d = m.ridge._pair(ref.views,ref.views,ref.experts[0].spec,ref.experts[0].tau)
    same = (y[:,None]==y[None,:]) & ~np.eye(len(y),dtype=bool)
    common = d[same].mean()
    expected = np.array([(d[i,same[i]].sum()+common)/5 for i in ids])
    np.testing.assert_allclose(expected,nbr.radius)
    a,b = nbr.evaluate(ref,f)
    for j in range(6):
        np.testing.assert_allclose(a[:,j],np.sort(d[:,y==j],axis=1)[:,:2].mean(1),atol=1e-11)
        np.testing.assert_allclose(b[:,j],np.sort((d/expected)[:,y==j],axis=1)[:,:2].mean(1),atol=1e-11)


def test_two_directions_and_held_budgets():
    rng=np.random.default_rng(274)
    y=np.repeat(np.arange(16),5)
    r=rng.normal(size=(len(y),16))+.9*np.eye(16)[y]
    w=r+rng.normal(size=r.shape)
    b=r[:,:6].copy()
    dist=(rng.uniform(.1,2,r.shape),rng.uniform(.1,2,r.shape))
    rule,_=m.prior.learn(r,w,b,y,5)
    scale,steps,audit=m.learn(rule,r,w,b,dist,y,5)
    _,_,u,v,raw,z=m.signals(rule,r,w,b,dist)
    ds=m._directions(v,raw,z,scale)
    assert np.all(ds['positive']*ds['negative']==0)
    assert np.all(ds['positive'][z<=0]==0)
    assert np.all(ds['negative'][z>=0]==0)
    assert set(steps)==set(m.ARMS)
    for j,side,sign in [('positive',y>=6,1),('negative',y<6,-1)]:
        start=sign*u[side]
        end=start+sign*steps['full'][j]*ds[j][side]
        assert ((start<0)&(end>=0)).sum()<=1
        assert (m.expit(end)-m.expit(start)).sum()<=1+1e-9
        assert 0<=steps['full'][j]<=audit['cap'][j]
    assert m._strength(u,np.zeros(len(y)),y,y<6,.5,5)==0


def test_r10_control_rank_invariance_and_no_query_coupling():
    data=example(574,80)
    y=np.repeat(np.arange(16),5)
    ids=np.array([f'obs_{i}' for i in range(len(y))])
    def fit(lo,hi,last=None,b=None):
        idx=slice(lo*5,hi*5)
        return m.fit(take(data,idx),None,data['teacher_probs'][idx],y[idx],ids[idx],
                     dict(fixed(),ridge=.001),last,b)
    b=fit(0,6)
    first=fit(6,11,b,b)
    c=fit(11,16,first,b)
    q=example(148,27)
    out=c.evaluate(q,None,None)
    single=c.evaluate(take(q,[7]),None,None)
    base=c.head.evaluate(q)
    control=c.rule.score(base['reference'],base['whiten'],c.anchor.evaluate(q)[0][0])
    np.testing.assert_allclose(out['URP'],control['URP'])
    np.testing.assert_allclose(out['guard'],control['full'])
    for key,scores in out.items():
        np.testing.assert_allclose(single[key][0],scores[7],atol=1e-10)
        for side in [slice(None,6),slice(6,None)]:
            np.testing.assert_array_equal(scores[:,side].argmax(1),out['URP'][:,side].argmax(1))
    gaps={k:m.prior._gap(v) for k,v in out.items()}
    assert np.all(gaps['URP']<=gaps['veto']+1e-12)
    assert np.all(gaps['veto']<=gaps['guard']+1e-12)
    assert np.all(gaps['counter']<=gaps['full']+1e-12)
    assert np.all(gaps['full']<=gaps['stage_veto']+1e-12)
    ids[55]=ids[0]
    with pytest.raises(ValueError,match='Repeated'):
        fit(11,16,first,b)


def test_runner_requires_all_rows(tmp_path):
    cfg=runner.read(runner.COUNTER)
    keys=[runner.suite.expected(runner.local(cfg,p),rx) for p,rx in runner.units(cfg)]
    assert cfg['input_path']=='S0Q0' and len(keys)==9 and len(set.union(*keys))==387
    with pytest.raises(FileNotFoundError):
        runner.verify(cfg,tmp_path)
    with pytest.raises(ValueError,match='five'):
        m.arms(1,5)
