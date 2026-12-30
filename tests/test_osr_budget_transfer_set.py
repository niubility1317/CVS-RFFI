import numpy as np
import torch
import pytest
from experiments.osr import budget_transfer_set as m


def test_excludes_whole_identity_both_sides_and_reference_half():
    n=8
    row=np.arange(20*n)
    x=np.broadcast_to(row[:,None,None]*1000+row[None,:,None],(len(row),len(row),20))
    pairs=m.split_pairs(x,n)
    v=pairs[:,:,:,0]
    assert (((v//1000)%20//10)!=((v%1000)%20//10)).all()
    for fold in range(3):
        z,y,parts=m.training_subset(pairs,np.arange(len(row)),fold)
        assert ((z[:,:,:,0]//1000//20)%3!=fold).all()
        assert ((z[:,:,:,0]%1000//20)%3!=fold).all()
        assert len(y)==sum(len(k) for k in parts)
    with pytest.raises(ValueError):
        m.split_pairs(x[:10],n)


def test_order_invariance_and_no_coupling():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    net=m.OpenList().eval()
    x=torch.randn(3,6,10,20)
    order=torch.tensor([2,3,0,4,5,1])
    expected=net(x).detach()
    torch.testing.assert_close(net(x[:1]),expected[:1])
    torch.testing.assert_close(net(x[:,order].flip(2)),expected[:,order])


def test_registration_and_inference_on_small_synthetic_example():
    torch.set_num_threads(1)
    n=6
    rng=np.random.default_rng(0)
    data=rng.normal(size=(120,n,15))
    covariates=rng.normal(size=(120,120,20)).astype('f')
    pairs=m.split_pairs(covariates,n)
    nets,w,alpha,stats=m.cross_validation(data,pairs,rng.random(120),dict(steps=3,verifier_seed=10),'cpu')
    assert len(nets)==3 and len(w)==4 and 0<=alpha<=1
    assert (np.array(stats['brier_final'])<=np.array(stats['brier_base'])+1.e-9).all()
    for net in nets:
        y=net.logits(pairs[:3])
        assert y.shape==(3,n) and np.isfinite(y).all()
    def inputs(count):
        iq=rng.normal(size=(count,2,256))
        views=(iq[:,0]+1j*iq[:,1],rng.normal(size=(count,7,32)),rng.normal(size=(count,7,32)))
        return views,m.field.measure(iq),tuple(rng.normal(size=(count,5)) for _ in range(4))
    ref=(*inputs(120),nets,w,alpha)
    extra=rng.normal(size=(4,3))
    logits=m.decisions(ref,*inputs(3),rng.normal(size=(3,6,4,2)),rng.normal(size=(3,6,2)),
                      np.arange(3),np.arange(3),*extra)
    np.testing.assert_array_equal(logits[:,m.ARMS.index('prior')],extra[0])
    np.testing.assert_array_equal(logits[:,m.ARMS.index('field')],extra[2])
