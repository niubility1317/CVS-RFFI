"""Within-domain clean teacher reuse, paired features and compact multirate filtering."""
from types import SimpleNamespace
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import bindings as b
from fit import policy, guide
from intervention import SEED, pair_views
from iq_inverse import Residual, power
from measurement import physical_loss
from medium import SixScenes, STEPS, model as medium_model
from many import LONG_STEPS, Balanced
from panel import EFFICIENT_ARMS as ARMS
import refine_run as rr

RUN = "20261215-phase1-iq-efficient-wisig-lora-m16-r29"
FAST = ("Q4","Q5")
PAIRED = ("Q1","Q3","Q5","Q7")
FOLDED = ("Q2","Q3","Q5")


class FoldedLocal(nn.Module):
    """Retain all four samples as channels and predict four independent output filters."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(14*4,96,3,padding=1),
                   *[Residual(96,d) for d in (1,4,8,16)],nn.Conv1d(96,12*4,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        n,c,t = x.shape
        frames = x.view(n,c,t//4,4).transpose(2,3).reshape(n,4*c,t//4)
        out = self.net(frames)
        return out.view(n,12,4,t//4).transpose(2,3).reshape(n,12,t)


class ThreeVisits(SixScenes):
    """In U visit both environments each time. Alternate clean positions on L."""
    def clean_slots(self, anchors, phase):
        labeled = anchors<self.nL
        return np.stack((labeled & (phase%2==0),labeled & (phase%2==1)),1)


def steps(side,arm):
    if arm in FAST:
        return {"wisig":4700,"lora":12450}[side]
    return LONG_STEPS[side] if arm=="Q6" else STEPS[side]


def model(arm):
    if arm not in ARMS:
        raise ValueError("Unknown efficiency arm")
    net = medium_model("U3")
    if arm in FOLDED:
        net.context.kernel.local = FoldedLocal()
    return net


def paired_loss(h,confidence):
    # Adjacent rows are different observations of the same physical packet.
    similarity = F.cosine_similarity(h[::2],h[1::2])
    return ((1-similarity)*confidence[::2]).mean()


def loss(net,arm,ref,project,x,y,s,offset,side,clean,*,auxiliary=None):
    full,denoised,timing,state = net.training_parts(y)
    value = physical_loss(full,denoised,timing,y,x,s,offset)
    ground,teacher,h0 = clean
    confidence,label = teacher.softmax(1).max(1)
    keep = confidence>=.95
    features = project(full)
    pred,h = b.forward(ref,features,side)
    value = value + .26*guide(pred,h,teacher,h0) + .08*(
        F.cross_entropy(pred,label,reduction="none")*keep).mean()
    value = value + .10*F.smooth_l1_loss(features,ground)
    if arm in PAIRED:
        value = value + .12*paired_loss(h,confidence)
    if arm=="Q7":
        # Emphasize teacher direction on weak/clean examples. Simulator is training-only.
        ratio = power(y-s).mean(1)/power(s).mean(1).clamp_min(1e-8)
        weight = .03/(ratio+.03)
        value = value + .20*(weight*confidence*(1-F.cosine_similarity(h,h0))).mean()
    if auxiliary is not None:
        value = value + auxiliary(state,denoised)
    return value,keep


@torch.no_grad()
def build_cache(side,root):
    start = time.monotonic()
    src = b.source_parent(side)
    bank = rr.training_bank(side,src)
    ref,_,project = b.get_reader(side)
    width = 96 if side=="wisig" else 16
    for i in range(0,len(bank),width):
        ground = project(b.tensor(bank[i:i+width,0]))
        batch = (ground,*b.forward(ref,ground,side))
        if not i:
            values = [torch.empty((len(bank),*v.shape[1:]),dtype=v.dtype) for v in batch]
        for dst,v in zip(values,batch):
            dst[i:i+width].copy_(v)
    if not all(t.isfinite().all() for t in values):
        raise ValueError("Nonfinite clean cache")
    with (root/"clean.pt").open("xb") as f:
        torch.save(dict(side=side,source=str(src),reader_seed=reader_seed(side),values=values),f)
    print("CLEAN_CACHE",side,len(bank),[tuple(v.shape) for v in values],
          round(time.monotonic()-start,2),flush=True)


def reader_seed(side):
    return 2026092701 if side=="wisig" else 2026092702


def read_cache(side,root):
    cache = torch.load(root/"clean.pt",map_location="cpu",weights_only=True)
    n = sum(b.ROLES[side])-300
    if (cache["side"],cache["source"],cache["reader_seed"])!=(side,str(b.PARENT/side),reader_seed(side)):
        raise ValueError("Wrong teacher cache")
    values = cache["values"]
    if len(values)!=3 or any(len(v)!=n for v in values) or values[1].shape!=(n,b.CLASSES[side]):
        raise ValueError("Wrong source cache dimensions")
    return tuple(v.cuda() for v in values)


def recipe(side,arm,training):
    if side not in b.SIDES or arm not in ARMS:
        raise ValueError("Invalid domain or row")
    cfg = SimpleNamespace(RUN=RUN,ARMS=(arm,),SEED=SEED,STEPS=steps(side,arm),model=model,
                          exposures=1,graph=True,backup_every=4000,sample=pair_views)
    if training:
        src = b.source_parent(side)
        mates = np.load(src/"mate.npy",allow_pickle=False)
        sampler = ThreeVisits if arm in FAST else (Balanced if arm=="Q6" else SixScenes)
        cfg.sample = sampler(mates,b.ROLES[side][0],side,True)
        cache = read_cache(side,b.RUNS/RUN/side)
        cfg.with_ids = True
        def cached(net,key,ref,project,x,y,s,offset,ids,domain):
            clean = tuple(v.index_select(0,ids) for v in cache)
            return loss(net,key,ref,project,x,y,s,offset,domain,clean)
        cfg.loss = cached
    return cfg


def smoke(side):
    root = b.RUNS/RUN/side
    build_cache(side,root)
    ref,exact,project = b.get_reader(side)
    cfg = recipe(side,"Q5",True)
    bank = rr.training_bank(side,b.source_parent(side))
    ids,x,y,s,offset = cfg.sample(bank,cfg.sample.mates,cfg.sample.nL,None,
                                  8 if side=="lora" else 48,side)
    net = rr.init(side,"Q5",cfg,bank)
    indices = torch.tensor(ids.tolist(),device=y.device)
    cache = read_cache(side,root)
    with torch.no_grad():
        ground = project(x)
        for old,v in zip((ground,*b.forward(ref,ground,side)),cache):
            torch.testing.assert_close(old,v.index_select(0,indices),atol=2e-4,rtol=2e-4)
    val,_ = cfg.loss(net,"Q5",ref,project,x,y,s,offset,indices,side)
    val.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    with torch.no_grad():
        if not val.isfinite() or rr.decide(ref,exact(net(y)),side).shape!=(len(y),):
            raise ValueError("Bad cache smoke")
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,float(val.detach()),flush=True)


if __name__=="__main__":
    action,side = sys.argv[1:3]
    if action=="smoke" and side in b.SIDES:
        policy()
        smoke(side)
    else:
        rr.main(recipe(side,sys.argv[3],action=="train"))
