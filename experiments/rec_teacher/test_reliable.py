"""Independent check for unchanged update semantics and no fold leakage from shared indexing."""
from copy import deepcopy
import sys
import torch
import test_crossfit
from choice_fit import optimize,optimizer
from common import CYCLE, PREVIOUS, RELIABLE, SIDE
from crossfit import ARMS,A,D,Gate
from reliable import evidence


def check():
    assert RELIABLE and CYCLE==15 and "crossfit-"+SIDE in PREVIOUS
    torch.manual_seed(712)
    n=160
    p=torch.rand(n,A,6).softmax(-1)
    h=torch.randn(n,A,32)
    z=torch.randn(n,A,24,dtype=torch.complex64)
    e=evidence(p,h,z)
    torch.testing.assert_close(e,evidence(p.flip(-1),h,z))
    torch.testing.assert_close(e[:1],evidence(p[:1],h[:1],z[:1]))
    x=torch.randn(n,A,D)
    rx=(torch.arange(n//4)%5).repeat_interleave(4)
    aux=torch.rand(n,A,3)
    weights=torch.ones(n)
    data=(x,aux,weights,rx)
    models={a:Gate(a) for a in ARMS}
    other=deepcopy(models)
    before=optimizer(models)
    after=optimizer(other)
    before.zero_grad(set_to_none=True)
    losses=torch.stack([g.loss(*data) for g in models.values()])
    losses.sum().backward()
    for g in models.values():
        for net in g.nets:
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
    before.step()
    fast=optimize(other,after,data)
    torch.testing.assert_close(fast,losses.detach(),rtol=0,atol=0)
    for a,g in models.items():
        for k,v in g.state_dict().items():
            assert torch.equal(v,other[a].state_dict()[k]),(a,k)
    torch.manual_seed(9)
    net=Gate("STABLE")
    old=net(x,p)
    x[:,:,D-8:]=100.
    assert torch.equal(old,net(x,p))
    print("PASS unchanged per-head gradient clipping, independent folds and parameter updates")


if __name__=="__main__":
    test_crossfit.exercise(*sys.argv[1:],cycle=15)
    check()
