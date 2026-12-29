"""Parent-relative acceptance guards using independent synthetic packets during training."""
import numpy as np
import torch
from torch.nn import functional as F

from . import boundary
from .source import require
from .synthetic import energy_loss, schedule, synthesize

REFERENCE_SEED=2026122942
MARGIN=.02
# E, cap on nonmember score, lower bound on accepted genuine
WEIGHTS={"cbase":[0.0025,0,0],"cguard":[0.0025,0.0125,0.00625],"cflip":[0.0025,0.0125,0.00625],"cfixed":[0.0025,0.0125,0.00625],"cnok":[0.0025,0.0125,0],"cnoe":[0,0.0125,0.00625],"cweak":[0.001,0.0125,0.00625],"ctight":[0.005,0.025,0.0125]}
ROWS=list(WEIGHTS)
COLUMNS=['genuine','rival','unique','unknown','accepted_parent','unknown_violation',
         'pull','repel','energy','upper','retention','weighted_loss']


def membership(z):
    require(z.shape==(42,160),'Expected 6 x 5 supports, 6 members, 6 siblings')
    z=F.normalize(z,dim=-1)
    known=F.normalize(z[:30].reshape(6,5,160).mean(1),dim=-1)
    return (z[30:]@known.T).chunk(2)


class ProtectedEpisodes:
    def __init__(self,mode,source,reader,extract):
        self.mode=mode
        self.base=boundary.BoundaryEpisodes('benergy' if WEIGHTS[mode][0] else 'brepel',source)
        self.plan=schedule(REFERENCE_SEED,111)
        if WEIGHTS[mode][1]:
            raw=synthesize(REFERENCE_SEED,'blend',True)
            require(not reader.training and not any(p.requires_grad for p in reader.parameters()),
                    'E50 reference must stay frozen')
            z,_=extract(reader,raw.reshape(-1,2,256))
            self.parent=z.reshape(6,36,11,160).detach()
            self.iq=torch.utils.dlpack.from_dlpack(raw).cuda()
        rng=np.random.default_rng(REFERENCE_SEED+9)
        self.swaps=[rng.permutation(6)[:3] for _ in self.plan] if mode=='cflip' else None

    def pack(self,bank,i):
        a,b,s,k,u=self.plan[i]
        probes=np.r_[k,u]
        if self.swaps is not None:
            j=self.swaps[i]
            probes[j],probes[j+6]=u[j],k[j]
        ref=bank[int(a),k.tolist(),:5].flatten(0,1)
        return torch.cat((ref,bank[int(b),probes.tolist(),5+int(s)]))

    def batch(self,i):
        real=self.base.batch(i)
        if not WEIGHTS[self.mode][1]:
            return real,None
        return torch.cat((real,self.pack(self.iq,i))),self.pack(self.parent,i)


def guard(z,reference,tau,fixed=False):
    require(not reference.requires_grad,'Frozen parent required')
    known,nonmember=membership(z)
    old_known,old_nonmember=membership(reference)
    u=nonmember.amax(1)
    old_u=old_nonmember.amax(1)
    cap=torch.full_like(u,tau-MARGIN) if fixed else old_u.clamp(min=tau-MARGIN,max=tau)
    upper=boundary.SLOPE*F.relu(u-cap).mean()
    good=(old_known.diagonal()>=tau)&(old_known.diagonal()==old_known.amax(1))
    # Normalize by total queries so one rare retained member cannot dominate a step.
    keep=boundary.SLOPE*(F.relu(tau-known.diagonal())*good).mean()
    return upper,keep,u.mean(),good.float().mean(),(u>cap).float().mean()


def loss(z,reference,mode,tau):
    we,wo,wk=WEIGHTS[mode]
    end=120 if we else 48
    require(z.shape==(end+(42 if wo else 0),160),'Mismatched auxiliary exposure')
    g,b=boundary.scores(z[:48])
    pull=F.softplus(boundary.SLOPE*(tau-g)).mean()
    repel=F.softplus(boundary.SLOPE*(b-tau)).mean()
    unique=((g>=tau)&(b<tau)).float().mean()
    energy=upper=keep=u=good=violation=z.new_zeros(())
    if we:
        energy,_=energy_loss(z[48:end],'eratio')
    if wo:
        upper,keep,u,good,violation=guard(z[end:],reference,tau,fixed=mode=='cfixed')
    total=.005*pull+.015*repel+we*energy+wo*upper+wk*keep
    stats=torch.stack([g.mean(),b.mean(),unique,u,good,violation,pull,repel,energy,upper,keep,total])
    return total,stats.detach()
