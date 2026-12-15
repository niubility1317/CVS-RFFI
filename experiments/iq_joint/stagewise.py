"""Cross early and late observation diversity without changing inference."""
import numpy as np
import torch

import bindings as b
from fit import pair_indices
from iq_inverse import power
from intervention import intervention_loss
from many import extra_bank
from panel import STAGE_ARMS as ARMS

RUN = "20261215-phase1-iq-stagewise-wisig-lora-m10-r20"
EARLY = ("G2","G3","G4")
LATE = ("G3","G4")
SLOT_SEED = 2026121582


class EarlyViews:
    """Match the exact S3 packet, environment and clean-replacement sequence."""
    def __init__(self,side,extra=None):
        self.side = side
        self.cut,nU = b.ROLES[side]
        n = self.cut+nU-300
        self.extra = extra_bank(side,n) if extra is None else extra
        self.rng = np.random.default_rng(SLOT_SEED)
        self.seen = np.zeros((n,12),bool)
        self.clean = np.zeros(n,np.int32)
        self.corrupt = np.zeros(n,np.int32)

    def __call__(self,bank,mates,nL,rng,half,side):
        if side!=self.side or nL!=self.cut or len(bank)!=len(self.seen):
            raise ValueError("Mismatched early training source")
        ids,kind,mask = pair_indices(len(bank),mates,nL,rng,half)
        slot = np.tile(self.rng.integers(0,6,half),2)
        old = slot==0
        x = bank[ids,0]
        data = np.empty((len(ids),2,x.shape[1]),np.complex64)
        data[old] = bank[ids[old,None],1+2*kind[old,None]+np.arange(2)]
        data[~old] = self.extra[ids[~old],slot[~old]-1,kind[~old]]
        data[mask] = x[mask,None]
        self.seen[ids[~mask],2*slot[~mask]+kind[~mask]] = True
        np.add.at(self.clean,ids[mask],1)
        np.add.at(self.corrupt,ids[~mask],1)
        tx = b.tensor(x)
        timing = torch.tensor(((~mask)&(side=="wisig")).astype(int).tolist(),device=tx.device)
        return ids,tx,b.tensor(data[:,0]),b.tensor(data[:,1]),timing

    def coverage(self):
        result = {}
        for role,sl in (("L",slice(None,self.cut)),("U",slice(self.cut,None))):
            u = self.seen[sl].sum(1)
            result[role] = dict(packets=len(u),unique=int(u.sum()),min_views=int(u.min()),
                                full=int((u==12).sum()),corrupt=int(self.corrupt[sl].sum()),
                                clean=int(self.clean[sl].sum()))
        return result


def local_risk(estimate, received, noiseless):
    """Bounded pre-alignment loss; removed interference is only available in training."""
    def energy(v):
        return power(v).reshape(len(v),-1,64).mean(-1)
    error = energy(estimate-noiseless)
    noise = energy(received-noiseless)
    floor = 1e-4*power(noiseless).mean(1,True)+1e-8
    return .10*(error/(error+noise+floor)).mean()


def loss(net,arm,ref,project,x,y,s,offset,side):
    penalty = local_risk if arm=="G4" else None
    return intervention_loss(net,"E1",ref,project,x,y,s,offset,side,measurement_penalty=penalty)
