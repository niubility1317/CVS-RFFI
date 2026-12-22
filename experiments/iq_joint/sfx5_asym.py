"""One asymmetric channel budget per experiment, independent of the native aperture."""
import torch
from torch import nn
from torch.nn import functional as F

import lcd6_shared as m
from panel import SFX5_ASYM_ARMS as KEYS
from fingerprint_preserve import margin
from bindings import forward

# For each row the same channel widths are used on both native lengths.
# Axial MLP, modal MLP, editor stem, fusion, direction, curve, decision, stream, axial local.
BUDGETS = {"control": (144,160,48,64,96,32,48,32,128),
           "strong": (96,96,32,48,48,16,24,16,64),
           "max": (48,64,24,32,24,8,12,8,32)}
CONFIG = {k:(tuple(BUDGETS)[i//3],i%3) for i,k in enumerate(KEYS)}


def core(model):
    return model.base.parent.library.base.base


def layers(model):
    from iq_inverse import Residual
    lib = core(model)
    prior = lib.tc.prior
    for module in (prior.cycle, prior.modes):
        for layer in module.layers:
            yield layer.mlp, 1, 3, 0
            yield layer.local, 1, 3, 8
    for layer in prior.modes.transform[:4]:
        yield layer.mlp, 1, 3, 1
    for idx, blocks in enumerate((lib.net.stem,lib.net.combine),2):
        for block in blocks:
            if hasattr(block,"gate"):
                yield block,"gate","out",idx
    for branch in (prior.base,prior.wave):
        for unit in branch.modules():
            if isinstance(unit,Residual) and unit.op[2].in_channels>=96:
                yield unit.op,2,5,9
    for direction in model.base.parent.library.heads:
        for block in direction.blocks[:4]:
            yield block.mix,0,2,4
    for curve in (model.base.natural,model.base.hard):
        yield curve.context,0,2,5
    head = model.base.head
    yield head.prior.state,0,2,6
    yield (head.stream,head.anchor),0,0,7


def resolve(block,left,right,kind):
    if kind==7:
        return block[0][left],block[1][right]
    if isinstance(left,int):
        return block[left],block[right]
    return getattr(block,left),getattr(block,right)


@torch.no_grad()
def collect(model, batches, *, pairs=None, observe=None):
    """Activation moments include an intercept for least-squares reconstruction."""
    moments, handles = [], []
    def hook(index, kind):
        def record(mod, args):
            h = args[0].detach()
            if isinstance(mod,(nn.Conv2d,nn.Conv1d)):
                h = h.movedim(1,-1)
            if kind in (5,6,7):
                h = h.reshape(h.size(0),-1,h.size(-1))
            else:
                h = h.flatten(0,-2)
            # The same cap for every activation, regardless of signal length.
            h = h[...,::max(1,h.size(-2)//4096),:]
            x = F.pad(h,(0,1),value=1.)
            g = (x.transpose(-1,-2)@x).double()
            moments[index] = g if moments[index] is None else moments[index]+g
        return record
    try:
        for i,args in enumerate(layers(model) if pairs is None else pairs):
            _,target = resolve(*args)
            moments.append(None)
            handles.append(target.register_forward_pre_hook(hook(i,args[3])))
        for y in batches:
            (model if observe is None else observe)(y)
    finally:
        for h in handles:
            h.remove()
    if any(g is None or not (g[...,-1,-1]>0).all() or not g.isfinite().all() for g in moments):
        raise ValueError("Incomplete source activations")
    return [g.cpu() for g in moments]


def selection(gram, linear, keep, kind, tail=0):
    size = linear.size(1)
    n = size-tail
    if gram is None:
        idx = torch.arange(keep,device=linear.device)
        if kind in (8,9):
            groups = 8 if kind==8 else 4
            idx = torch.arange(n,device=linear.device).view(groups,-1)[:,:keep//groups].flatten()
        idx = torch.cat((idx,torch.arange(n,size,device=linear.device)))
        return idx,F.pad(linear[:,idx],(0,1))
    c = gram/gram[-1,-1]
    ridge = c.diag()[:-1].mean().clamp_min(1.e-9)*1.e-5
    cov = c + ridge*torch.eye(size+1,dtype=c.dtype,device=c.device)
    precision = torch.linalg.inv(cov).diagonal()[:n]
    score = linear[:,:n].double().square().sum(0)/precision
    indices = torch.arange(n,device=linear.device)
    if kind==9:
        # Keep one complete GN group per grouped convolution block.
        group = score.view(4,2,-1).sum(2).argmax(1)
        idx = indices.view(4,2,-1)[torch.arange(4,device=linear.device),group].flatten()
    elif kind==8:
        top = score.view(8,-1).topk(keep//8,dim=1).indices
        idx = indices.view(8,-1).gather(1,top).flatten().sort().values
    else:
        idx = score.topk(keep).indices.sort().values
    # Retain all direct inputs and the intercept, also for each fold independently.
    idx = torch.cat((idx,torch.arange(n,size,device=linear.device)))
    keep_bias = torch.cat((idx,idx.new_tensor([size])))
    fit = torch.linalg.solve(cov[keep_bias][:,keep_bias],cov[keep_bias,:size])
    return idx,(fit@linear.double().T).T.to(linear)


@torch.no_grad()
def fold(a,b,keep,kind,moment):
    from pdv_distill import folded_slice
    tail = b.weight.size(1)-a.weight.size(2)
    bases = [selection(None if moment is None else moment[i],w.T,keep,kind,tail)
             for i,w in enumerate(b.weight)]
    ids = torch.stack([v[0] for v in bases])
    fit = torch.stack([v[1] for v in bases])
    u = folded_slice(a,outputs=ids[:,:keep])
    v = folded_slice(b,inputs=ids)
    v.weight.copy_(fit[:,:,:-1].transpose(1,2))
    v.bias.copy_(b.bias+fit[:,:,-1][:,None])
    return u,v


@torch.no_grad()
def prune(model, budget, moments=None, *, pairs=None, widths=None):
    # Perform surgery on CPU. All modules are subsequently moved by the caller.
    pairs = list(layers(model)) if pairs is None else pairs
    if moments is not None and len(moments)!=len(pairs):
        raise ValueError("Wrong calibration depth")
    for i,(block,left,right,kind) in enumerate(pairs):
        a,b = resolve(block,left,right,kind)
        moment = None if moments is None else moments[i]
        if kind==9:
            if budget!="max":
                continue
            keep = a.out_channels//2
        else:
            keep = (BUDGETS[budget] if widths is None else widths)[kind]
        if kind in (5,6,7):
            if keep==a.weight.size(2):
                continue
            u,v = fold(a,b,keep,kind,moment)
            if kind==7:
                block[0][left],block[1][right] = u,v
            else:
                block[left],block[right] = u,v
            continue
        w = b.weight.flatten(1)
        n = w.size(1)
        if keep==n:
            continue
        idx,projection = selection(moment,w,keep,kind)
        rows = torch.cat((idx,idx+n)) if kind in (2,3) else idx
        if kind in (0,8,9):
            conv = nn.Conv1d if kind==9 else nn.Conv2d
            u = conv(a.in_channels,keep,a.kernel_size,a.stride,a.padding,a.dilation,a.groups)
            v = conv(keep,b.out_channels,1)
            if kind==9:
                old = block[3]
                norm = nn.GroupNorm(4,keep,eps=old.eps)
                norm.weight.copy_(old.weight[idx])
                norm.bias.copy_(old.bias[idx])
                block[3] = norm
        else:
            u = nn.Linear(a.in_features,len(rows))
            v = nn.Linear(keep,b.out_features)
        u.weight.copy_(a.weight[rows])
        u.bias.copy_(a.bias[rows])
        v.weight.copy_(projection[:,:-1].reshape_as(v.weight))
        v.bias.copy_(b.bias + projection[:,-1])
        if kind in (2,3):
            block.gate,block.out = u,v
        else:
            block[left],block[right] = u,v
    return model.eval().requires_grad_(False)


def skeleton(key,n):
    return prune(m.build("SFX5",n),CONFIG[key][0])


def train_layers(model,budget):
    for args in layers(model):
        kind = args[3]
        if kind in (0,1,2,3) or (kind==8 and budget!="control") or (kind==9 and budget=="max"):
            for unit in resolve(*args):
                unit.requires_grad_(True)
    core(model).net.branches.requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


def edited(lib, y, a, t, weights, logits, state):
    z = m.anchor(lib.tc.value,lib.tc.prior.coef,y,a,t,weights,logits,state)
    h = lib.net.encode(y,a,t[:,0],logits,state)
    d,v = lib.net.edit(h,y,a,z)
    p = m.orientation(y,z.detach())[0]
    both = torch.stack(((1-p)*d[:,0],p*d[:,1]),1)
    return h,v,z,both,z+both.sum(1)


def normalized(d, target, scale, floor):
    den = target.abs().square().mean(-1) + (scale.flatten()*floor).square()
    return ((d-target).abs().square().mean(-1)/den).mean()


def front_loss(lib, teacher, aux, data, budget):
    a,t,w,logits,state,y = (data[k] for k in ("a","terms","weights","logits","state","y"))
    p = lib.tc.prior
    base = p.base(y) if budget=="max" else a
    clean,_,shift = logits.softmax(1).split(1,1)
    def align(signal):
        b,q = m.phase_tie(base,signal,shift)
        return (1-clean)*q*(b-base)
    wave = align(p.wave(y)) if budget=="max" else t[:,1]
    terms = torch.stack((align(p.cycle(y)),wave,align(p.modes(y))),1)
    with torch.no_grad():
        ht,vt,zt,dt,ft = edited(teacher,y,a,t,w,logits,state)
    h,v,z,d,f = edited(lib,y,base,terms,w,logits,state)
    scale = m.rms(a)
    coef = (w@p.coef)[:,:,None]
    prior = normalized((base-a)+((terms-t)*coef).sum(1),torch.zeros_like(a),scale,.025)
    tc = normalized(z-a,zt-a,scale,.04)
    # One shared energy denominator per packet. Preserve which group actually contributes.
    edits = ((d-dt).abs().square().mean(-1).sum(1) /
             (dt.abs().square().mean(-1).sum(1)+(.006*scale.flatten()).square())).mean()
    fused = normalized(f-a,ft-a,scale,.04)
    hidden = F.smooth_l1_loss(h,ht)+F.smooth_l1_loss(v,vt)
    pred = aux(v)
    branch = m.decode(pred[:,:,:384],12)*.035*scale[:,None]
    feat = pred[:,:,384:].reshape(len(y),16,-1,12,8).mean(2)
    detail = F.smooth_l1_loss(feat,data["hidden"])
    detail = detail+normalized(branch.flatten(0,1),data["edits"].flatten(0,1),
                               scale.repeat_interleave(12,0),.015)
    loss = .4*prior + .6*tc + .3*edits + fused + .2*hidden + .025*detail
    return loss,torch.stack((loss,prior,tc,edits,fused,hidden,detail)).detach()


def guide_loss(model, side, reader, transform, y, anchor, original, clean):
    # The original readout and the pruned field are compared after the entire frozen base.
    def read(x):
        return forward(reader,transform(x),side)[0]
    with torch.no_grad():
        confidence,label = read(clean).softmax(1).max(1)
        before = margin(read(original),label)
        a,b = (before[:24]>0).chunk(2)
        unstable = F.pad((a!=b).float().repeat(2),(0,2))
        weight = confidence*(1+unstable)
    student = model.field(y,anchor)
    now = margin(read(student),label)
    risk = (weight*(F.softplus(-now)-F.softplus(-before))).mean()
    injury = (confidence*(before>0)*F.relu(before.clamp(0.,2.)-now-.02)).mean()
    delta = (student-original)/m.rms(original)
    wave = delta.abs().square().mean()
    # Clean controls in the last two positions receive extra waveform protection.
    identity = delta[-2:].abs().square().mean()
    loss = risk + .75*injury + 180.*wave + 500.*identity
    return loss,torch.stack((loss,risk,injury,wave,identity,unstable.mean())).detach()
