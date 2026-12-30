import numpy as np
import torch
from scipy.special import logsumexp
from experiments.osr import budget_influence_set as m


def model():
    torch.set_num_threads(1)
    torch.manual_seed(123)
    return m.network.Member(m.network.OpenList().eval().requires_grad_(False),np.zeros(20),np.ones(20))


def test_recompute_matches_removing_one_name_at_a_time():
    rng=np.random.default_rng(1)
    v=rng.normal(size=(3,7,10,20))
    net=model()
    raw,d=m.influence(net,v)
    for j in range(7):
        z=net.logits(np.delete(v,j,axis=1))
        expected=logsumexp(raw,axis=1)-np.log(7)-logsumexp(z,axis=1)+np.log(6)
        np.testing.assert_allclose(expected,d[:,j],atol=2.e-6)
    alone=m.influence(net,v[:1])[1]
    np.testing.assert_allclose(alone,d[:1],atol=2.e-6)


def test_signed_utility_and_probe_independence():
    rng=np.random.default_rng(0)
    nets=[model() for _ in range(3)]
    terms=rng.normal(size=(120,6,15))
    pairs=rng.normal(size=(120,6,10,20))
    weights,alpha,stats=m.calibrate(nets,terms,pairs)
    assert 0<=alpha<=1 and len(weights)==6
    assert np.all(np.asarray(stats['loss_live'])<=np.asarray(stats['loss_base'])+1.e-8)
    assert np.array_equal(m.advantage(np.array([[[1.,1.],[0.,1.],[0.,0.]]])),[[1.,0.,-1.]])
    def sensors(k):
        s=rng.normal(size=(k,2,256))
        return (s[:,0]+1j*s[:,1],rng.normal(size=(k,7,48)),rng.normal(size=(k,7,48))),m.network.field.measure(s),tuple(rng.normal(size=(k,5)) for _ in range(4))
    ref=(*sensors(120),nets,weights,alpha)
    prior,anchor,base,sig=rng.normal(size=(4,4))
    pred=m.decisions(ref,*sensors(4),rng.normal(size=(4,6,4,2)),rng.normal(size=(4,6,2)),np.arange(4),
                     np.arange(4),prior,anchor,base,sig)
    np.testing.assert_array_equal(pred[:,m.ARMS.index('prior')],prior)
    np.testing.assert_array_equal(pred[:,m.ARMS.index('field')],base)
