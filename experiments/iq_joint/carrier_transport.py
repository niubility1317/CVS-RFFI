"""Carrier-frame regression and covariance transport on aggregate source moments."""
import torch
from torch import nn

import covariance_iq as base
from covariance_iq import PARENT, RANK, coordinates, grouped, rms, signal_basis
from panel import CARRIER_TRANSPORT_ARMS as KEYS


# Real-linear vs complex-linear. With vs without Gaussian moment transport.
CONFIG = dict(zip(KEYS,((False,False),(True,False),(False,True),(True,True)),strict=True))


def group_keys(group):
    if group!=0:
        raise ValueError("Single transport fit")
    return KEYS


def sym(a):
    return (a+a.mH)*.5


def transport(a,b):
    # Optimal positive map for positive definite, regularized covariance matrices.
    d,u = torch.linalg.eigh(sym(a))
    if d.min()<=0:
        raise ValueError("Nonpositive predicted covariance")
    s = (u*d.sqrt())@u.mH
    inv = (u*d.rsqrt())@u.mH
    e,v = torch.linalg.eigh(sym(s@b@s))
    return sym(inv@((v*e.clamp_min(0.).sqrt())@v.mH)@inv)


def reals(v):
    return torch.cat((v.real,v.imag),-1)


def affine(stats,match):
    # Rows are [1, restored, clean]. Include a free conditional intercept.
    d = (stats.size(1)-1)//2
    if stats[0,0].real<=0:
        raise ValueError("Missing observations")
    moment = stats/stats[0,0].real
    mean = moment[0,1:]
    cov = sym(moment[1:,1:]-mean.conj()[:,None]*mean[None])
    rr,rx,xx = cov[:d,:d],cov[:d,d:],cov[d:,d:]
    eye = torch.eye(d,dtype=rr.dtype,device=rr.device)
    ridge = .01*xx.diagonal().real.mean().clamp_min(1.e-7)*eye
    # Ridge toward the identity. The shared floor also bounds the covariance map.
    linear = torch.linalg.solve(rr+ridge,rx+ridge)
    estimated = sym(linear.mH@rr@linear)
    if match:
        linear = linear@transport(estimated+ridge,xx+ridge)
    offset = mean[d:]-mean[:d]@linear
    delta = linear-eye
    if delta.is_complex():
        delta = torch.cat((reals(delta),reals(1j*delta)),0)
        offset = reals(offset)
    return torch.cat((delta,offset[None]),0).float()


def solve(z,x,level):
    if z.ndim!=2 or z.size(1)!=RANK or x.shape!=z.shape or level.shape!=(len(z),):
        raise ValueError("Mismatched clean and restored coordinates")
    counts = torch.bincount(level,minlength=4)
    if len(counts)!=4 or not len(z):
        raise ValueError("Missing or invalid bins")
    fits = {}
    for wide in (False,True):
        v = torch.cat((z,x),1).cpu().to(torch.complex128)
        if wide:
            a,b = v.chunk(2,1)
            v = torch.cat((reals(a),reals(b)),1)
        v = torch.cat((torch.ones_like(v[:,:1]),v),1)
        pooled = v.mH@v/len(v)
        stats = []
        for i in range(4):
            row = v[level.cpu()==i]
            stats.append(row.mH@row+128*pooled)
        for k,(w,match) in CONFIG.items():
            if wide==w:
                fits[k] = torch.stack([affine(c,match) for c in stats])
                if not fits[k].isfinite().all():
                    raise ValueError("Nonfinite moment fit")
    return fits,counts.tolist()


class Recovery(base.Recovery):
    def __init__(self,key,backbone,n):
        if key not in KEYS:
            raise ValueError("Unexpected transport arm")
        super().__init__("WNR3",backbone,n)
        self.key = key
        self.weight = nn.Parameter(torch.zeros(4,2*RANK+1,2*RANK),requires_grad=False)

    def synthesize(self,encoded):
        z,rotation,h,index = encoded
        weight = self.weight[index]
        step = (reals(h)[:,:,None]*weight[:,:-1]).sum(1)+weight[:,-1]
        d = torch.complex(*step.chunk(2,1))
        change = (d@self.basis.mH)*rotation.conj()
        unit = z/rms(z)
        change = change-unit*(unit.conj()*change).mean(1,True)
        return z+rms(z)*change*(.02/rms(change)).clamp_max(1.)
