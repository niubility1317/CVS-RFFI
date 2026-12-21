"""DCR4 structured TC1 and editor compression. Both apertures share every width."""
import torch
from torch import nn
from torch.nn import functional as F

import sfx5_curves as base
from sfx5_asym import core, selection
from panel import DCR_TC_ARMS as TC, DCR_EDIT_ARMS as EDIT


# Modal transformer depth, MLP width, modal/cycle axial MLP widths,
# local channels, output refit, gradient steps. Original = 4,384,256,256,128.
TC_PLAN = dict(zip(TC,(
    (4,320,256,256,128,0,0), (4,256,256,256,128,1,0),
    (4,128,256,256,128,0,0), (4,128,256,256,128,1,256),
    (4,48,256,256,128,1,0), (4,48,256,256,128,1,256),
    (3,384,256,256,128,1,0), (3,128,256,256,128,1,256),
    (2,192,256,256,128,1,256), (1,96,256,256,128,1,256),
    (0,0,256,256,128,1,0), (4,384,128,256,128,0,0),
    (4,128,128,256,128,1,256), (2,128,96,160,128,1,256),
    (1,64,64,96,80,1,256), (0,0,32,32,32,1,0),
),strict=True))

# Shared editor stem (four gated blocks), fusion (two), gradient steps.
EDIT_PLAN = dict(zip(EDIT,(
    (112,128,0), (128,96,0), (96,128,0), (96,128,256),
    (64,128,0), (64,128,256), (32,128,0), (32,128,256),
    (128,48,0), (128,48,256), (80,80,0), (80,80,256),
    (48,64,0), (48,64,256), (24,32,256), (8,16,256),
),strict=True))


def spec(key):
    return TC_PLAN[key] if key in TC else EDIT_PLAN[key]


def blocks(model,tc):
    lib = core(model)
    if tc:
        for group in (lib.tc.prior.modes,lib.tc.prior.cycle):
            for layer in group.layers:
                yield layer.mlp,0
                yield layer.local,8
        for layer in lib.tc.prior.modes.transform[:-2]:
            yield layer.mlp,1
    else:
        for j,part in enumerate((lib.net.stem,lib.net.combine)):
            for layer in part[1:-1]:
                yield layer,2+j


def endpoints(block,kind):
    return (block.gate,block.out) if kind in (2,3) else (block[1],block[3])


@torch.no_grad()
def thin(model,key,grams=None):
    tc = key in TC
    lib = core(model)
    if tc:
        depth,modal,mode,cycle,local,_,_ = spec(key)
        transform = lib.tc.prior.modes.transform
        if depth<4:
            lib.tc.prior.modes.transform = nn.Sequential(*transform[:depth],*transform[-2:])
    for i,(block,kind) in enumerate(blocks(model,tc)):
        if tc:
            width = modal if kind==1 else (local if kind==8 else (mode if i<12 else cycle))
        else:
            width = spec(key)[kind-2]
        a,b = endpoints(block,kind)
        w = b.weight.flatten(1)
        size = w.size(1)
        if width==size:
            continue
        ids,proj = selection(None if grams is None else grams[i],w,width,kind)
        rows = torch.cat((ids,ids+size)) if kind in (2,3) else ids
        if kind in (0,8):
            left = nn.Conv2d(a.in_channels,width,a.kernel_size,a.stride,a.padding,a.dilation,a.groups)
            right = nn.Conv2d(width,b.out_channels,1)
        else:
            left = nn.Linear(a.in_features,len(rows))
            right = nn.Linear(width,b.out_features)
        left.weight.copy_(a.weight[rows])
        left.bias.copy_(a.bias[rows])
        right.weight.copy_(proj[:,:-1].reshape_as(right.weight))
        right.bias.copy_(b.bias+proj[:,-1])
        if kind in (2,3):
            block.gate,block.out = left,right
        else:
            block[1],block[3] = left,right
    return model.eval().requires_grad_(False)


def build(key,parent,n):
    net = base.build("DGD0","DCR4",n)
    if key in EDIT and parent in TC:
        thin(net,parent)
    elif parent!="DCR4":
        raise ValueError("Mismatched front-end ancestry")
    return thin(net,key)


@torch.no_grad()
def collect(net,y,tc):
    # The input to each affected projection includes an explicit intercept.
    grams,handles,inputs,targets = [],[],[],[]
    def observe(index):
        def capture(mod,args):
            h = args[0]
            if h.ndim==4:
                h = h.movedim(1,-1)
            h = h.reshape(-1,h.size(-1))
            a = F.pad(h[::max(1,len(h)//2048)].double(),(0,1),value=1.)
            update = a.T@a
            grams[index] = update if grams[index] is None else grams[index]+update
        return capture
    lib = core(net)
    def before(mod,args):
        inputs.append(args[0].cpu())
    def after(mod,args,z):
        targets.append(z.cpu())
    try:
        for i,(block,kind) in enumerate(blocks(net,tc)):
            grams.append(None)
            handles.append(endpoints(block,kind)[1].register_forward_pre_hook(observe(i)))
        if tc:
            t = lib.tc.prior.modes.transform
            handles.extend((t.register_forward_pre_hook(before),t.register_forward_hook(after)))
        else:
            handles.extend((lib.net.stem.register_forward_pre_hook(before),
                            lib.net.combine.register_forward_pre_hook(lambda m,x: targets.append(x[0][...,128:].cpu()))))
        for wave in y.split(16):
            if tc:
                lib.tc.prior.modes(wave)
                lib.tc.prior.cycle(wave)
            else:
                lib(wave)
    finally:
        for h in handles:
            h.remove()
    if not all(g is not None and g.isfinite().all() for g in grams):
        raise ValueError("Missing or invalid activation statistics")
    x,z = torch.cat(inputs),torch.cat(targets)
    if len(x)!=len(y) or len(z)!=len(y) or not x.isfinite().all() or not z.isfinite().all():
        raise ValueError("Incomplete teacher activations")
    return [g.cpu() for g in grams],x,z


@torch.no_grad()
def modal_inputs(net,y):
    # Recompute the actual student input after upstream axial pruning.
    mode = core(net).tc.prior.modes
    parts = []
    handle = mode.transform.register_forward_pre_hook(lambda m,x: parts.append(x[0]))
    try:
        for wave in y.split(16):
            mode(wave)
    finally:
        handle.remove()
    return torch.cat(parts)


@torch.no_grad()
def project(net,x,target):
    # Fit the final two real modal coefficients to the full four-block teacher.
    tower = core(net).tc.prior.modes.transform
    layer = tower[-1]
    h = torch.cat([tower[:-1](v) for v in x.split(32)])
    a = F.pad(h.flatten(0,1).double(),(0,1),value=1.)
    ref = target.flatten(0,1).double()
    prior = torch.cat((layer.weight,layer.bias[:,None]),1).T.double()
    ridge = len(a)*1.e-5
    coef = torch.linalg.solve(a.T@a+ridge*torch.eye(a.size(1),device=x.device,dtype=a.dtype),
                              a.T@ref+ridge*prior).T
    layer.weight.copy_(coef[:,:-1])
    layer.bias.copy_(coef[:,-1])


def editable(net,key):
    if key in TC:
        return core(net).tc.prior.modes.transform
    lib = core(net).net
    modules = [lib.branches]
    for i,group in enumerate((lib.stem,lib.combine)):
        if spec(key)[i]<128:
            for layer in group[1:-1]:
                modules.extend([layer.gate,layer.out])
    return nn.ModuleList(modules)


def edit_targets(net,x,local):
    h = core(net).net
    a = h.stem(x)
    b = h.combine(torch.cat((a,local),-1))
    return a,b,h.branches(b)


def objective(net,teacher,key,x,z):
    if key in TC:
        pred = editable(net,key)(x)
        return F.mse_loss(pred.tanh(),z.tanh())+.05*F.mse_loss(pred,z)
    with torch.no_grad():
        a,b,edits = edit_targets(teacher,x,z)
    u,v,out = edit_targets(net,x,z)
    loss = F.mse_loss(out,edits)/edits.square().mean().clamp_min(1.e-7)
    return loss+.10*F.mse_loss(v,b)+.05*F.mse_loss(u,a)


def fit(net,teacher,key,cache,y,seed):
    _,x,z = cache
    if key in TC:
        if spec(key)[2]!=256:
            x = modal_inputs(net,y)
        if spec(key)[5]:
            project(net,x,z)
    steps = spec(key)[-1]
    history = []
    if not steps:
        return history
    params = list(editable(net,key).requires_grad_(True).parameters())
    opt = torch.optim.AdamW(params,lr=.00010,weight_decay=.0001,fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.000002)
    gen = torch.Generator().manual_seed(seed)
    total = x.new_zeros(2)
    for i in range(steps):
        idx = torch.randint(len(x),(16,),generator=gen).to(x.device)
        opt.zero_grad(set_to_none=True)
        loss = objective(net,teacher,key,x[idx],z[idx])
        loss.backward()
        norm = nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        total += torch.stack((loss.detach(),norm.detach()))
        if (i+1)%64==0:
            if not total.isfinite().all():
                raise FloatingPointError("Teacher alignment diverged")
            history.append((total/64).tolist())
            total.zero_()
    net.eval().requires_grad_(False)
    return history
