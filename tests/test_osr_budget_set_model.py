import numpy as np
import torch
from experiments.osr import budget_set_model as s


def test_pair_reordering_and_candidate_permutation_leave_membership_unchanged():
    torch.manual_seed(14)
    raw=torch.randn(5,8,15,16)
    net=s.Relation(16).eval()
    y=net(net.features(raw))
    perm=torch.randperm(8)
    ordered=net(net.features(raw[:,perm][:,:,torch.randperm(15)]))
    assert torch.allclose(y[0],ordered[0],atol=1.e-6)
    assert torch.allclose(y[2][:,perm],ordered[2],atol=1.e-6)
    assert torch.allclose(net(net.features(raw[:1]))[0],y[0][:1],atol=1.e-6)


def test_self_exclusion_and_scoring_layout():
    rng=np.random.default_rng(33)
    gram=rng.normal(size=(120,120,16)).astype('f')
    a,mu,sd,trace=s.fit(gram,6,'cpu',8,2)
    gram[np.arange(120),np.arange(120)]=99.
    b,_,_,logs=s.fit(gram,6,'cpu',8,2)
    assert np.array_equal(trace,logs)
    assert all(torch.equal(x,y) for x,y in zip(a.parameters(),b.parameters()))
    p=np.arange(4)
    t=rng.normal(size=(4,6,4,2))
    zero=np.zeros(4)
    state,v=s.combine(None,t,zero,zero,np.zeros((4,6,2)),p,p,zero)
    assert v.shape==(4,len(s.ARMS)) and np.array_equal(v[:,0],v[:,-1])
    assert np.array_equal(v[:,0],v[:,s.ARMS.index('no_network')])
