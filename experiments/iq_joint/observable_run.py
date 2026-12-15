"""Matched N5 continuations, invariant receiver summaries and directional paired learning."""
import sys
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import bindings as b
import efficient_run as clean
import path_n5_run as path_run
import joint_n5_run as joint
import refine_run as rr
from fit import load, policy, guide
from iq_inverse import power, gradient, delay, Residual
from measurement import physical_loss
from many import LONG_STEPS
from path_n5 import PathN5, scaled_targets
from panel import OBSERVABLE_ARMS as ARMS

RUN = "20261216-phase1-iq-observable-n5-wisig-lora-m16-r37"
WISIG_PARENT = "20261215-phase1-iq-physical-rx-completion-wisig-m23-r36"
SEED = 2026121661
STEPS = {"wisig":3134,"lora":8300}
PAIRED = ("O1","O3","O5","O7")
SUPERVISED = ("O4","O5","O6","O7")
STAGED = ("O6","O7")


class QualityFilter(nn.Module):
    """Complex transfer on two residuals, invariant to global phase in the predictor."""
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(12,96,1),*[Residual(96,d) for d in (1,2,4,8)])
        self.global_context = nn.Sequential(nn.AdaptiveAvgPool1d(1),nn.Conv1d(96,96,1),nn.SiLU())
        self.head = nn.Conv1d(96,4,1)
        self.transfer = nn.Sequential(nn.Conv1d(100,96,1),nn.SiLU(),nn.Conv1d(96,12,1))
        nn.init.zeros_(self.transfer[-1].weight)
        nn.init.zeros_(self.transfer[-1].bias)

    @staticmethod
    def summaries(y,s):
        # Individual packet and time block only. Do not use a batch average.
        def frame(v):
            return v.reshape(len(v),-1,64)
        parts = [frame(x) for x in (y,s,y-s,gradient(s),delay(y,1),delay(s,1))]
        energies = [power(x).mean(-1)+1e-7 for x in parts]
        features = [v.log() for v in energies[:4]]
        for i,j in ((0,1),(1,2),(0,4),(1,5)):
            cross = (parts[i]*parts[j].conj()).mean(-1)/(energies[i]*energies[j]).sqrt()
            features.extend((cross.real,cross.imag))
        return torch.stack(features,1)

    def forward(self,y,s):
        h = self.body(self.summaries(y,s))
        h = h+self.global_context(h)
        q = self.head(h)
        a = self.transfer(torch.cat((h,q),1)).tanh()
        w = F.interpolate(a,size=y.size(1),mode="linear",align_corners=False)
        kernels = torch.complex(w[:,::2],w[:,1::2]).chunk(2,1)
        def apply(k,x):
            return k[:,0]*x+.25*(k[:,1]*delay(x,1)+k[:,2]*delay(x,-1))
        # Direct correction is zero at initialization; no unconstrained IQ generation.
        return .08*apply(kernels[0],y-s)+.025*apply(kernels[1],gradient(s)),q.transpose(1,2)


class Observable(PathN5):
    def __init__(self,arm,checkpoint=None):
        if arm not in ARMS:
            raise ValueError("Unknown N5 continuation")
        super().__init__("Z0")
        if checkpoint is not None:
            load(checkpoint,self)
        if arm not in ("O0","O1"):
            self.path = QualityFilter()

    def optimizer_groups(self):
        params = list(self.base.parameters())+list(self.context.parameters())+list(self.repeat.parameters())
        groups = [dict(params=params,lr=.000012)]
        if self.path is not None:
            groups.append(dict(params=self.path.parameters(),lr=.00018))
        return groups


def stage(net,step,total):
    # First fifth: only new parameters. Frozen parameters have no gradients or weight decay.
    if step==1 or step==total//5+1:
        for layer in (net.base,net.context,net.repeat):
            layer.requires_grad_(step!=1)


def directed(h,h0,confidence,trace):
    # Use the lower-noise peer only if its identity feature is also closer to the clean one.
    with torch.no_grad():
        p = trace[...,11:13].mean(1)
        ratio = (p[:,1]/p.sum(1).clamp_min(1e-8)).reshape(-1,2)
        left = ratio[:,0]<ratio[:,1]
        sim = F.cosine_similarity(h,h0).reshape(-1,2)
        useful = torch.where(left,sim[:,0]>sim[:,1],sim[:,1]>sim[:,0])
        strength = (ratio[:,0]-ratio[:,1]).abs()
        weight = confidence[::2]*useful*strength/(strength+.01)
    a,bad = h[::2],h[1::2]
    peer = torch.where(left[:,None],a,bad).detach()
    student = torch.where(left[:,None],bad,a)
    return (weight*(1-F.cosine_similarity(student,peer))).mean()


def objective(net,arm,ref,project,x,y,s,offset,trace,ids,side,cache):
    target,teacher,h0 = (v.index_select(0,ids) for v in cache)
    confidence,label = teacher.softmax(1).max(1)
    keep = confidence>=.95
    z,estimate,timing,state = net.training_parts(y)
    loss = physical_loss(z,estimate,timing,y,x,s,offset)
    features = project(z)
    pred,h = b.forward(ref,features,side)
    loss = loss+.26*guide(pred,h,teacher,h0)+.08*(F.cross_entropy(
        pred,label,reduction="none")*keep).mean()+.10*F.smooth_l1_loss(features,target)
    if arm in PAIRED:
        loss = loss+.16*directed(h,h0,confidence,trace)
    if arm in SUPERVISED:
        exact = scaled_targets(trace)[...,[11,12,14,15]]
        loss = loss+.12*F.smooth_l1_loss(state,exact,beta=.15)
    return loss,keep


class TwoVisits(path_run.Aligned):
    def validate_coverage(self,result):
        if any(x["min_views"]<3 for x in result.values()):
            raise ValueError("Incomplete two-visit continuation")


def recipe(side,arm,training,seed=SEED):
    if side not in b.SIDES or arm not in ARMS:
        raise ValueError("Invalid row")
    cfg = SimpleNamespace(RUN=RUN,ARMS=(arm,),SEED=seed,STEPS=STEPS[side],
        parent=joint.origin,model=Observable,initialization="same-domain N5",
        base_steps=6000+LONG_STEPS[side],exposures=1,graph=False,fused=True,backup_every=4000)
    if training:
        src,_ = joint.origin(side)
        mates = np.load(src/"mate.npy",allow_pickle=False)
        cfg.sample = TwoVisits(mates,b.ROLES[side][0],side,True,seed=seed)
        cfg.sample.trace = path_run.load_trace(side,len(mates))
        cache = clean.read_cache(side,b.RUNS/clean.RUN/side)
        cfg.with_ids = True
        cfg.init_net = lambda key,folder: Observable(key,folder/"final.pt")
        cfg.loss = lambda *args: objective(*args,cache)
        if arm in STAGED:
            cfg.before_step = stage
    return cfg


def smoke(side,build=recipe,arm="O7"):
    cfg = build(side,arm,True)
    src,origin = joint.origin(side)
    ref,exact,project = b.get_reader(side)
    bank = rr.training_bank(side,src)
    net = rr.init(side,arm,cfg,bank)
    ids,x,y,s,offset,t = cfg.sample(bank,cfg.sample.mates,cfg.sample.nL,None,
                                    8 if side=="lora" else 48,side)
    with torch.no_grad():
        plain = Observable("O0",origin/"final.pt").cuda()
        torch.testing.assert_close(plain(y),net(y),rtol=1e-5,atol=1e-6)
        for j,v in ((11,s),(12,y-s)):
            torch.testing.assert_close(t[...,j],power(v).reshape(len(v),-1,64).mean(-1),
                                       rtol=2e-5,atol=2e-6)
    stage(net,1,cfg.STEPS)
    value,_ = cfg.loss(net,arm,ref,project,x,y,s,offset,t,
                       torch.tensor(ids.tolist(),device=y.device),side)
    value.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    with torch.no_grad():
        if norm<=0 or not value.isfinite() or rr.decide(ref,exact(net(y)),side).shape!=(len(y),):
            raise ValueError("Real source gradient or output failed")
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,float(value.detach()),flush=True)


if __name__=="__main__":
    action,side = sys.argv[1:3]
    if side=="wisig":
        import rx_run
        rx_run.bind()
        joint.N5_RUN = WISIG_PARENT
    if action=="smoke":
        policy()
        smoke(side)
    else:
        rr.main(recipe(side,sys.argv[3],action=="train"))
