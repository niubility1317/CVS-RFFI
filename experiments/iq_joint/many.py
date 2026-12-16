"""One packet per inference. Cross training diversity and update budget on a matched sequence."""
import numpy as np
import torch
from torch import nn

import bindings as b
from iq_inverse import Residual
from spectral import SpectralDual
from intervention import SEED, intervention_loss

RUN = "20261215-phase1-iq-many-wisig-lora-m10-r17"
ARMS = ("N1","N2","N3","N4","N5")
EXPANDED = ("N2","N4","N5")
LONG = ("N3","N4","N5")
LONG_STEPS = {"wisig":12536, "lora":33200}


class Pyramid(nn.Module):
    """Jointly estimate both residual filters using local, dilated and whole-packet context."""
    def __init__(self, local, *, mid=96, deep=256):
        super().__init__()
        self.local = local
        self.encode = nn.Sequential(nn.Conv1d(14,mid,8,4,2),Residual(mid,1),Residual(mid,4))
        self.slow = nn.Sequential(nn.Conv1d(mid,deep,8,4,2),
                                  *[Residual(deep,d) for d in (1,2,4,8,16,32)])
        self.global_affine = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Conv1d(deep,deep,1),
                                           nn.SiLU(), nn.Conv1d(deep,2*deep,1))
        self.up = nn.ConvTranspose1d(deep,mid,8,4,2)
        self.decode = nn.Sequential(Residual(mid,1),Residual(mid,4),nn.ConvTranspose1d(mid,12,8,4,2))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, features, *, adapter=None):
        x = self.encode(features)
        if adapter is None:
            h = self.slow(x)
        else:
            # B diag(c) A is parallel to the last 256-by-256 pointwise convolution.
            xdeep = self.slow[:-1](x)
            last = self.slow[-1].op
            activation = last[:-1](xdeep)
            path,coeff = adapter
            h = xdeep + last[-1](activation) + path(activation,coeff)
        a,c = self.global_affine(h).chunk(2,1)
        y = self.up(h * (1 + .5*a.tanh()) + c)
        return self.local(features) + self.decode(x+y)


class Many(SpectralDual):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__("J2")
        if arm=="N5":
            self.context.kernel = Pyramid(self.context.kernel)


def many_loss(net, arm, ref, project, x, y, signal, offset, side):
    return intervention_loss(net, "E1", ref, project, x, y, signal, offset, side)


def extra_bank(side, n):
    folder = b.RUNS/RUN/side
    meta = b.read(folder/"many.json")
    if (meta["side"],meta["source"],meta["views"],meta["seed"],meta["target_reads"],
            meta["U_label_reads"]) != (side,str(b.PARENT/side),12,SEED,0,0):
        raise ValueError("Incorrect extended bank")
    data = np.load(folder/"many.npy",mmap_mode="r",allow_pickle=False)
    if data.shape!=(n,5,2,2,b.N[side]) or data.dtype!=np.complex64:
        raise ValueError("Unexpected observation grid")
    return data


class Balanced:
    """Cycle once through each physical pair per role, independently of arm and schedule."""
    def __init__(self, mates, nL, side, expanded, extra=None, *, seed=SEED):
        ids = np.arange(len(mates))
        if (np.any(mates==ids) or not np.array_equal(mates[mates],ids)
                or np.any(mates[:nL]>=nL)):
            raise ValueError("Need disjoint within-role pairs")
        self.side = side
        self.rng = np.random.default_rng(seed)
        self.mates = mates
        self.nL = nL
        anchors = ids[ids<mates]
        self.streams = [self.stream(anchors[anchors<nL],6 if side=="wisig" else 1),
                        self.stream(anchors[anchors>=nL],18 if side=="wisig" else 3)]
        self.rounds = 6 if expanded else 1
        self.phase = self.rng.integers(10,size=len(ids))
        self.start = self.rng.integers(6,size=(len(ids),2))
        self.visits = np.zeros(len(ids),np.int32)
        self.counts = np.zeros((len(ids),2),np.int32)
        self.extra = extra
        if expanded and extra is None:
            self.extra = extra_bank(side,len(mates))

    def stream(self, anchors, width):
        tail = np.empty(0,np.int64)
        while True:
            order = self.rng.permutation(anchors)
            if len(order)%width:
                # A batch straddling permutations must still visit each pair at most once.
                if len(order)<2*width:
                    raise ValueError("Insufficient source pairs")
                while np.intersect1d(tail,order[:width]).size:
                    order = self.rng.permutation(anchors)
                tail = order[-width:]
            yield from order

    def clean_slots(self, anchors, phase):
        # Three clean slots per twenty inputs. Each branch has >=6 corruptions in eight visits.
        return np.stack(((phase==0)|(phase==6),phase==3),1)

    def plan(self, half):
        sizes = (half//8,half//2-half//8)
        a = np.concatenate([np.fromiter(stream,np.int64,k) for stream,k in zip(self.streams,sizes)])
        phase = (self.phase[a]+self.visits[a])%10
        clean = self.clean_slots(a,phase)
        idx = (self.start[a]+self.counts[a])%self.rounds
        np.add.at(self.visits,a,1)
        np.add.at(self.counts,a,(~clean).astype(np.int32))
        return np.r_[a,self.mates[a]],np.tile(idx,(2,1)),np.tile(clean,(2,1))

    def __call__(self, bank, mates, nL, rng, half, side):
        if side!=self.side or len(bank)!=len(self.mates) or nL!=self.nL:
            raise ValueError("Incompatible sample source")
        chosen,idx,clean = self.plan(half)
        ids = np.repeat(chosen,2)
        x = np.repeat(bank[chosen,0],2,axis=0)
        kinds = np.tile(np.arange(2),len(chosen))
        rounds = idx.ravel()
        old = rounds==0
        v = np.empty((len(ids),2,x.shape[1]),np.complex64)
        v[old] = bank[ids[old,None],1+2*kinds[old,None]+np.arange(2)]
        if self.extra is not None:
            v[~old] = self.extra[ids[~old],rounds[~old]-1,kinds[~old]]
        mask = clean.ravel()
        v[mask] = x[mask,None]
        tx = b.tensor(x)
        offset = torch.tensor(((~mask)&(side=="wisig")).astype(int).tolist(),device=tx.device)
        return ids,tx,b.tensor(v[:,0]),b.tensor(v[:,1]),offset

    def coverage(self):
        anchors = np.flatnonzero(np.arange(len(self.mates))<self.mates)
        result = {}
        for role,ids in (("L",anchors[anchors<self.nL]),("U",anchors[anchors>=self.nL])):
            counts = self.counts[ids]
            unique = np.minimum(counts,self.rounds).sum(1)
            result[role] = dict(packets=2*len(ids),unique=int(2*unique.sum()),
                                min_views=int(unique.min()),full=int(2*(unique==2*self.rounds).sum()),
                                corrupt=int(2*counts.sum()),clean=int(4*self.visits[ids].sum()-2*counts.sum()))
        return result
