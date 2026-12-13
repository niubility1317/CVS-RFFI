import numpy as np
import pytest
from experiments.pamf_phase2_practical.milkr import scalr_shortlist as m
from experiments.pamf_phase2_practical import scalr_stability_pilot as runner
from tests.test_milkr_adaptive_residual import example,fixed
from tests.test_scalr_incremental import take


def test_projected_margins_and_trace_shrinkage():
    rng=np.random.default_rng(127)
    z=rng.normal(size=(11,5))
    values=z[:,:,None]-z[:,None,:]
    width=np.arange(11)%4+2
    u=m.projection(values,width)
    for i,k in enumerate(width):
        np.testing.assert_allclose(u[i,:k],z[i,:k]-z[i,:k].mean(),atol=1e-10)
    x=rng.normal(size=(30,14))
    q=rng.normal(size=(11,14))
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    q/=np.linalg.norm(q,axis=1,keepdims=True)
    y=np.repeat(np.arange(6),5)
    pair=m.g.pairs(x@x.T,y)
    a,b=m.distributions(pair,q@x.T)
    means=x.reshape(6,5,-1).mean(1)
    v=((x-means[y])**2).sum(1).reshape(6,5).sum(1)/4
    reg=(4*v+5*v.mean())/9
    dist=((q[:,None]-means)**2).sum(2)/1.2
    np.testing.assert_allclose(a,-dist/v.mean(),atol=1e-10)
    np.testing.assert_allclose(b,-dist/reg-np.log(reg/v.mean()),atol=1e-10)


def test_candidate_miss_and_previous_peak():
    z=np.array([[1.,3.,4.,5.,6.],[4.,3.,2.,1.,0.]])
    target=m._memory(z,np.array([[6.,1.],[1.,4.]]),.8)
    np.testing.assert_allclose(target[:,:2].max(1),z[:,:2].max(1))
    np.testing.assert_array_equal(target[:,2:],z[:,2:])
    miss=m._fit((z,z[:,::-1]),np.full(2,2),np.array([5,4]),np.arange(2),5)
    assert miss.weights[0]==0


def test_all_stages_streaming_and_group_decisions():
    f=example(271,130)
    y=np.repeat(np.arange(26),5)
    ids=np.array([f'p{j}' for j in range(len(y))])
    def train(lo,hi,prev=None,base=None):
        s=slice(lo*5,hi*5)
        return m.fit(take(f,s),None,f['teacher_probs'][s],y[s],ids[s],dict(fixed(),ridge=.001),prev,base)
    b=train(0,6)
    q=example(175,97)
    previous=b
    for lo,hi in [(6,11),(11,16),(16,26)]:
        if lo==16:
            second=previous
        state=train(lo,hi,previous,b)
        values,diag=state.decisions(q)
        assert set(values)==set(m.arms(5,hi-6))
        one,meta=state.decisions(take(q,[9]))
        np.testing.assert_array_equal(meta[0],diag[9])
        assert diag.shape==(97,12) and np.all((diag[:,[5,11]]>=2)&(diag[:,[5,11]]<=5))
        base=values['parallel'].argmax(1)
        np.testing.assert_array_equal(base,np.where(base<6,diag[:,0],diag[:,6]))
        for name,v in values.items():
            np.testing.assert_allclose(v[9],one[name][0],atol=1e-10)
            if name not in m.CONTROLS:
                np.testing.assert_array_equal(base<6,v.argmax(1)<6)
            if name in ('pair2','pair3','pair5','full','full_raw'):
                pos=np.where((base<6)[:,None],diag[:,:5],diag[:,6:11])
                size=int(name[-1]) if name.startswith('pair') else np.where(base<6,diag[:,5],diag[:,11])[:,None]
                assert np.all(((pos==v.argmax(1)[:,None])&(np.arange(5)<size)).any(1))
        previous=state
    ids[80]=ids[0]
    with pytest.raises(ValueError,match='Repeated'):
        train(16,26,second,b)


def test_raw_matrix(tmp_path):
    cfg=runner.read(runner.SHORTLIST)
    jobs=[runner.suite.expected(runner.local(cfg,p),rx) for p,rx in runner.units(cfg)]
    assert cfg['input_path']=='S0Q0' and len(set.union(*jobs))==558
    with pytest.raises(FileNotFoundError):
        runner.verify(cfg,tmp_path)
    with pytest.raises(ValueError,match='K=5'):
        m.arms(1,5)


def test_first_session_history_links_follow_the_available_intervention():
    from experiments.pamf_phase2_practical.scalr_stability_readout import longitudinal
    labels=np.arange(26)
    bank={}
    for n in (0,5,10,20):
        q=labels[:6+n][::-1]
        bank[n]=q,list(range(len(q))),{name:q.copy() for name in m.arms(5,n)}
    bank[5][2]['history'][-1]=3
    rows=longitudinal(bank,labels,'P','R')
    matched={r['arm']:r for r in rows if r['n']==10 and r['cohort']=='old'}
    assert matched['history_old']['before_correct']==5
    assert matched['history_old']['regained']==1
    assert matched['history_new']['before_correct']==6
    assert matched['history_new']['regained']==0
