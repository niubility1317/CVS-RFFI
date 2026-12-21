"""Physically prune only inactive outputs and late policy features of frozen SFX5."""
import torch
from torch import nn
from torch.nn import functional as F

from panel import SFX5_GUARD_ARMS as KEYS
from lcd6_shared import build
from pdv_distill import FOLDS, folded_slice, fold_loss
from sfx5_asym import fold
from risk_field_run import clip_folds

# Joint-policy state width, stream width, context width, soft policy supervision.
CONFIG = dict(zip(KEYS,(
    (48,32,32,False), (48,32,32,False), (40,28,32,False),
    (32,20,32,False), (24,16,32,False), (12,8,32,False),
    (32,20,32,True), (24,16,32,True), (12,8,32,True),
    (12,8,28,True), (12,8,20,True), (12,8,10,True),
),strict=True))
GROUPS = (KEYS[:2],KEYS[2:6],KEYS[6:8],KEYS[8:])


class BinaryProjection(nn.Module):
    """The only two coordinates read by native_detail.expected, in the original layout."""
    def __init__(self,linear):
        super().__init__()
        ix = torch.tensor([5*i+j for i in range(4) for j in (0,1)])
        self.score = folded_slice(linear,outputs=ix[None].expand(FOLDS,-1))

    def forward(self,x):
        logits = self.score(x).unflatten(-1,(4,2))
        return F.pad(logits,(0,3)).flatten(-2)


@torch.no_grad()
def moments(h,rx):
    if h.shape[:2]!=(FOLDS,len(rx)):
        raise ValueError("Wrong activation or source grouping")
    grams = []
    for j in range(FOLDS):
        x = F.pad(h[j,rx!=j].double(),(0,1),value=1.)
        if not len(x):
            raise ValueError("Empty training fold")
        grams.append(x.T@x)
    return torch.stack(grams).cpu()


@torch.no_grad()
def calibration(base,x,ref,rx):
    stats = {}
    def record(name):
        def run(layer,args):
            if name in stats:
                raise ValueError("Unexpected repeated projection")
            stats[name] = moments(args[0],rx)
        return run
    blocks = (base.head.prior.state[2],base.head.anchor[0],
              base.natural.context[2],base.hard.context[2])
    handles = [module.register_forward_pre_hook(record(i)) for i,module in enumerate(blocks)]
    try:
        iq = x[None,:,:2048].expand(FOLDS,-1,-1)
        for curve in (base.natural,base.hard):
            curve.context(iq)
        base.head(x,ref)
    finally:
        for h in handles:
            h.remove()
    if len(stats)!=4 or not all(g.isfinite().all() for g in stats.values()):
        raise ValueError("Missing calibration inputs")
    return stats


@torch.no_grad()
def compress(model,key,stats=None):
    s,t,c,_ = CONFIG[key]
    base = model.base
    # Heads 0,1 use native frames (up to 32). Heads 2..7 receive the common
    # analysis representation: 1 frame at 256 samples and 6 frames at 8192.
    for net in base.parent.library.heads[2:]:
        net.views = nn.Parameter(net.views[:,:6].clone(),requires_grad=False)
    if key!=KEYS[0]:
        for curve in (base.natural,base.hard):
            curve.head[2] = BinaryProjection(curve.head[2])
    parts = ((base.head.prior.state,0,base.head.prior.state,2,s),
             (base.head.stream,0,base.head.anchor,0,t),
             (base.natural.context,0,base.natural.context,2,c),
             (base.hard.context,0,base.hard.context,2,c))
    for i,(first,a,last,b,width) in enumerate(parts):
        if first[a].weight.size(2)!=width:
            first[a],last[b] = fold(first[a],last[b],width,(6,7,5,5)[i],
                                     None if stats is None else stats[i])
    return model.eval().requires_grad_(False)


def skeleton(key,n):
    return compress(build("SFX5",n),key)


def objective(outputs,teacher,rx):
    # Keep the teacher's sign and local separation of alternative actions.
    # Each fold trains exclusively on its four permitted receivers.
    scale = teacher.square().mean(2,keepdim=True).sqrt().clamp_min(.003)
    t,s = teacher/scale,outputs/scale
    error = F.smooth_l1_loss(s,t,reduction="none").mean(2)
    kl = F.kl_div(s.log_softmax(2),t.softmax(2),reduction="none").sum(2)
    close = (-t.abs()).exp()
    near = (F.smooth_l1_loss(s,t,reduction="none")*close).mean(2)
    return fold_loss(error+.4*kl+2*near,rx)


def train_head(head,x,ref,rx,targets,seed,epochs):
    head.requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(),lr=.00008,weight_decay=.0001,fused=True)
    if len(x)%312:
        raise ValueError("Expected complete source batches")
    batches = len(x)//312
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,batches*epochs,eta_min=.000002)
    gen = torch.Generator().manual_seed(seed)
    history = []
    for e in range(epochs):
        total = x.new_zeros(2)
        for ix in torch.randperm(len(x),generator=gen).view(-1,312):
            ix = ix.to(x.device)
            opt.zero_grad(set_to_none=True)
            loss = objective(head(x[ix],ref[ix]),targets[:,ix],rx[ix])
            loss.backward()
            norm = clip_folds(head)
            opt.step()
            schedule.step()
            total += torch.stack((loss.detach(),norm.mean()))
        if not total.isfinite().all():
            raise FloatingPointError("Nonfinite policy loss")
        history.append((total/batches).tolist())
        print("DISTILL",e+1,history[-1],flush=True)
    return head.eval().requires_grad_(False),history


@torch.no_grad()
def finish(net,common,y):
    selected = net.base.apply_head(net.base.design(common))[0]
    return net.field(y,selected)
