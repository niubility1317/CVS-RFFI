"""One-for-one replacement of selected source slots, with fixed scene totals."""
import numpy as np
import torch
from hard_replay import Replay
from many import Balanced
from iq_inverse import power


def add_independent_noise(y,signal,trace,twins,generator):
    # Original first columns and their mates share a simulator realization.
    # Reuse the same new unit-noise vector across the two mates, scaled per observation.
    a=len(y)//2
    raw=torch.randn((a//2,y.shape[1]),dtype=y.dtype,device=y.device,generator=generator)
    sigma=trace[1::2,:,12].mean(1,keepdim=True).sqrt()
    proposed=signal[1::2]+raw.repeat(2,1)*sigma
    mask=twins[:,None]
    y[1::2]=torch.where(mask,proposed,y[1::2])
    trace[1::2,:,12]=torch.where(mask,power(y[1::2]-signal[1::2]).reshape(
        len(twins),-1,64).mean(-1),trace[1::2,:,12])


class TwinReplay(Replay):
    def __init__(self,mates,nL,side,seed,src,steps,half,*,levels=None,extra=None):
        super().__init__(mates,nL,side,seed,src,"uniform",levels=levels,extra=extra)
        self.redrawn=np.zeros(len(mates),np.int64)
        self.index=np.zeros(18,np.int64)
        self.budget=np.zeros(18,np.int64)
        self.generator=None
        self.seed=seed
        # Independent dry walk of integer positions only, no additional IQ or training.
        plan=Balanced(mates,nL,side,True,extra=1,seed=seed)
        for _ in range(steps):
            ids,slots,clean=plan.plan(half)
            anchors=ids[:half//2]
            key=self.keys(anchors,2*slots[:half//2]+np.arange(2))
            np.add.at(self.budget,key[~clean[:half//2].any(1)],1)
        # For each four eligible pairs in a stratum, make two noise twins.
        # One keeps the suburban scene twice, the other keeps the urban scene twice.
        self.budget=self.budget//4*4

    def keys(self,ids,code):
        scene=self.scenes[ids[:,None],code]
        return 9*(ids>=self.nL)+3*scene[:,0]+scene[:,1]-3

    def choose(self,half):
        ids,codes=super().choose(half)
        anchors=ids[:half:2]
        plan=codes[:half].reshape(-1,2)
        active=np.zeros(len(anchors),bool)
        for i in np.flatnonzero((plan>=0).all(1)):
            anchor=anchors[i]
            key=self.keys(anchors[i:i+1],plan[i:i+1])[0]
            position=self.index[key]
            self.index[key]+=1
            col=position%4
            if position>=self.budget[key] or col>=2:
                continue
            chosen=plan[i,col]
            self.seen[anchor,plan[i,1-col]]-=1
            self.seen[anchor,chosen]+=1
            self.redrawn[anchor]+=1
            plan[i,:]=chosen
            active[i]=True
        codes[half:]=codes[:half]
        self.active=np.tile(active,2)
        return ids,codes

    def __call__(self,bank,mates,nL,rng,half,side):
        batch=super().__call__(bank,mates,nL,rng,half,side)
        _,_,y,s,_,trace=batch
        self.twins=torch.tensor(self.active.tolist(),device=y.device,dtype=torch.bool)
        if self.generator is None:
            self.generator=torch.Generator(device=y.device).manual_seed(self.seed+971)
        add_independent_noise(y,s,trace,self.twins,self.generator)
        return batch

    def coverage(self):
        result=super().coverage()
        anchors=np.flatnonzero(np.arange(len(self.mates))<self.mates)
        if not np.array_equal(self.index//4*4,self.budget):
            raise ValueError("Incomplete twin schedule")
        for role,ids in (("L",anchors[anchors<self.nL]),("U",anchors[anchors>=self.nL])):
            unique=(self.seen[ids]>0).sum(1)+self.redrawn[ids]
            count=int(2*self.redrawn[ids].sum())
            result[role].update(unique=int(2*unique.sum()),min_views=int(unique.min()),
                                noise_twins=count,original_unique=int(2*(self.seen[ids]>0).sum()))
        return result
