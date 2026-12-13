import numpy as np
import pytest

from experiments.pamf_phase2_practical.milkr import scalr_actions as m
from experiments.pamf_phase2_practical import scalr_stability_pilot as runner
from tests.test_milkr_adaptive_residual import example,fixed
from tests.test_scalr_incremental import take


def test_physical_shot_folds_are_disjoint_and_balanced():
    y=np.repeat(np.arange(11),5)
    ids=np.random.default_rng(28).permutation(len(y))
    parts=list(m.folds(y,ids))
    assert len(parts)==5
    for train,held in parts:
        assert not set(ids[train]).intersection(ids[held])
        np.testing.assert_array_equal(y[held],np.arange(11))
        assert (np.bincount(y[train])==4).all()
    np.testing.assert_array_equal(np.sort(np.concatenate([v for _,v in parts])),np.arange(len(y)))
    ids[1]=ids[0]
    with pytest.raises(ValueError,match='unique'):
        list(m.folds(y,ids))


def test_edge_kernel_orientation_and_identity_permutation():
    rng=np.random.default_rng(123)
    y=np.repeat(np.arange(11),5)
    bank={}
    for i,(lo,hi) in enumerate([(0,6),(6,11),(0,11)]):
        a,b=(rng.uniform(size=(len(y),hi-lo)).argsort(1)[:,:2]+lo).T
        if i==2:
            a,b=bank[0][0],bank[1][0]
        bank[i]=a,b,rng.uniform(-1,1,len(y))
    keep=np.ones(len(y),bool)
    M,edges=m.diffusion(bank,y,keep)
    assert np.linalg.eigvalsh(M).min()>0 and edges>0
    assert (M[:6,6:]==0).all()
    gap=rng.normal(size=len(y))
    v=m.corrections(bank,gap,y,keep,M,5)
    np.testing.assert_allclose(v[:2],-v[:2].transpose(0,2,1),atol=1e-12)
    perm=np.r_[rng.permutation(6),6+rng.permutation(5)]
    alt={j:(perm[a],perm[b],p) for j,(a,b,p) in bank.items()}
    N,_=m.diffusion(alt,perm[y],keep)
    other=m.corrections(alt,gap,perm[y],keep,N,5)
    np.testing.assert_allclose(v,other[:,perm][:,:,perm],atol=1e-11)


def test_counterfactual_controls_and_per_sample_inference():
    f=example(274,55)
    y=np.repeat(np.arange(11),5)
    ids=np.array([f'row-{j}' for j in range(len(y))])
    def fit(i,prev=None):
        return m.fit(take(f,i),None,f['teacher_probs'][i],y[i],ids[i],dict(fixed(),ridge=.001),prev,prev)
    b=fit(y<6)
    c=fit(y>=6,b)
    q=example(701,241)
    out=c.evaluate(q,None,None)
    one=c.evaluate(take(q,[117]),None,None)
    parent=c.parent.evaluate(q,None,None)
    assert set(out)==set(m.ARMS) and c.audit['actions']['outer_rows']==55
    for key in (*m.CONTROLS,'r13'):
        np.testing.assert_array_equal(out[key],parent['full' if key=='r13' else key])
    old=lambda name:out[name].argmax(1)<6
    for key,z in out.items():
        np.testing.assert_allclose(z[117],one[key][0],atol=1e-10)
    for name in ('graph_rank','identity_rank','rank_safe'):
        np.testing.assert_array_equal(old(name),old('stage_veto'))
    np.testing.assert_array_equal(old('parallel'),old('graph_parallel'))
    for name in ('prior_only','switch_value','switch_safe','no_graph','no_risk','full'):
        assert np.all(old('parallel')<=old(name)) and np.all(old(name)<=old('stage_veto'))
    assert np.all(old('r11')<=old('open_value'))
    ids[31]=ids[0]
    with pytest.raises(ValueError,match='Repeated'):
        fit(y>=6,b)


def test_s0q0_matrix(tmp_path):
    cfg=runner.read(runner.ACTIONS)
    jobs=[runner.suite.expected(runner.local(cfg,p),rx) for p,rx in runner.units(cfg)]
    assert cfg['input_path']=='S0Q0' and len(set.union(*jobs))==549
    with pytest.raises(FileNotFoundError):
        runner.verify(cfg,tmp_path)
    with pytest.raises(ValueError,match='Five'):
        m.arms(1,5)
