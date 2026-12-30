from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn
from experiments.osr import budget_differential as m


class Features(nn.Module):
    def __init__(self):
        super().__init__()
        self.basis=nn.Linear(512,160,bias=True)
    def forward(self,x):
        z=self.basis(x.reshape(len(x),-1))
        return dict(t_emb=torch.sin(z),f_emb=z.tanh(),pa_local=z*z)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=Features()
        self.core=SimpleNamespace(id_backbone=self.net)
    def features(self,x):
        parts=self.net(x)
        return parts['t_emb']+parts['pa_local']


def test_read_only_and_no_other_packet_dependence():
    c=dict(directions=16,sensitivity_seed=m.SEED,microbatch=4)
    model=Encoder()
    with pytest.raises(ValueError):
        m.Reader(model,c,'cpu')
    model.eval().requires_grad_(False)
    r=m.Reader(model,c,'cpu')
    x=np.random.default_rng(7).normal(size=(4,2,256)).astype('f')
    r.smoke()
    whole=r.read(x)
    one=r.read(x[:1])
    rotated=r.read(np.stack((-x[:,1],x[:,0]),axis=1))
    for a,b,d in zip(whole,one,rotated,strict=True):
        np.testing.assert_allclose(a[:1],b,atol=1.e-6)
        np.testing.assert_allclose(a,d,atol=1.e-5)
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())


def test_signed_increment_and_ambiguity_protection():
    old=np.array([.1,-.3])
    values=np.zeros((2,4,6))
    values[:,:,1]=[[1,1,1,-.1],[-1,-2,-3,-4]]
    z=m.decisions(values,old)
    assert z[0,0]>.1 and z[0,1]==.1
    assert z[1,0]<z[1,1]<-.3
    np.testing.assert_allclose(z,-m.decisions(-values,-old))
