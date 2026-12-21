"""Block removal in TC1 and the shared 12-editor path, with source-only waveform KD."""
from torch import nn
import torch
import dcr4_front as front
from panel import DCR_BLOCK_ARMS as KEYS
from sample_field import rms


# Pyramid slow blocks, wave prior 1/2 deep blocks, modal/cycle axial depths,
# drop modal attention, editor stem/fusion depths; -1 removes the entire deep path.
PLANS = dict(zip(KEYS,(
    (3,6,6,6,6,False,4,2), (0,6,6,6,6,False,4,2),
    (-1,6,6,6,6,False,4,2), (6,0,6,6,6,False,4,2),
    (6,6,0,6,6,False,4,2), (6,2,2,6,6,False,4,2),
    (6,0,0,6,6,False,4,2), (6,-1,-1,6,6,False,4,2),
    (6,6,6,2,6,True,4,2), (6,6,6,2,2,True,4,2),
    (2,2,2,4,4,True,4,2), (0,0,0,4,4,True,4,2),
    (-1,0,0,4,4,True,2,1), (-1,-1,-1,2,2,True,2,1),
    (-1,-1,-1,1,1,True,1,1), (-1,-1,-1,0,0,True,0,0),
),strict=True))
INDEX = {6:(0,1,2,3,4,5),4:(0,1,4,5),3:(0,2,5),2:(0,5),1:(0,),0:()}


class ShortPyramid(nn.Module):
    def __init__(self,full):
        super().__init__()
        self.local,self.encode,self.decode = full.local,full.encode,full.decode

    def forward(self,x):
        return self.local(x)+self.decode(self.encode(x))


class NoResidual(nn.Module):
    def forward(self,x):
        return torch.zeros_like(x)


def thin(net,key):
    slow,w1,w2,m,c,drop,stem,fusion = PLANS[key]
    lib = front.core(net)
    p = lib.tc.prior
    kernel = p.base.context.kernel
    if slow==-1:
        p.base.context.kernel = ShortPyramid(kernel)
    elif slow<6:
        kernel.slow = nn.Sequential(kernel.slow[0],*[kernel.slow[1+j] for j in INDEX[slow]])
    for unit,n in zip(p.wave.priors,(w1,w2),strict=True):
        old = unit.deep
        if n==-1:
            unit.deep = NoResidual()
        elif n<6:
            unit.deep = nn.Sequential(old[0],*[old[j+1] for j in INDEX[n]],old[-1])
    for model,n in ((p.modes,m),(p.cycle,c)):
        if n<6:
            model.layers = nn.ModuleList([model.layers[j] for j in INDEX[n]])
    if drop:
        p.modes.transform = nn.Sequential(*p.modes.transform[-2:])
    for field,keep in (("stem",stem),("combine",fusion)):
        old = getattr(lib.net,field)
        if keep<len(old)-2:
            setattr(lib.net,field,nn.Sequential(old[0],*old[1:1+keep],old[-1]))
    return net.eval().requires_grad_(False)


def build(key,tc,ed,n):
    return thin(front.build(ed,tc,n) if ed!="none" else
                (front.base.build("DGD0","DCR4",n) if tc=="DCR4" else front.build(tc,"DCR4",n)),key)


def updates(net,key):
    slow,w1,w2,m,c,drop,stem,fusion = PLANS[key]
    lib = front.core(net)
    p = lib.tc.prior
    active = []
    if slow<6:
        active.append(p.base.context.kernel)
    for u,j in zip(p.wave.priors,(w1,w2),strict=True):
        if j<6:
            active.append(u)
    if m<6:
        active.extend([p.modes.encoder,p.modes.layers,p.modes.decode,p.modes.transform])
    if c<6:
        active.extend([p.cycle.encoder,p.cycle.layers,p.cycle.decode])
    if stem<4 or fusion<2:
        active.append(lib.net)
    return nn.ModuleList(active)


@torch.no_grad()
def teacher_outputs(net,y):
    # Signal targets are captured once from the selected immediate parent.
    lib = front.core(net)
    p = lib.tc.prior
    records = {k:[] for k in ("base","wave","modes","cycle","anchor","fused")}
    def capture(name):
        def save(layer,args,out):
            records[name].append((out[0] if isinstance(out,tuple) else out).cpu())
        return save
    handles = [getattr(p,k).register_forward_hook(capture(k)) for k in ("base","wave","modes","cycle")]
    try:
        for batch in y.split(16):
            a,f = lib(batch)
            records["anchor"].append(a.cpu())
            records["fused"].append(f[:,0].cpu())
    finally:
        for h in handles:
            h.remove()
    data = {k:torch.cat(v) for k,v in records.items()}
    if not all(z.shape==y.shape and z.isfinite().all() for z in data.values()):
        raise ValueError("Invalid teacher signals")
    return data


def objective(net,key,y,target):
    # Packet-wise relative IQ errors. The final fused signal also protects
    # interactions between phase alignment, TC1 and the shared editing blocks.
    lib = front.core(net)
    p = lib.tc.prior
    slow,w1,w2,m,c,_,stem,fusion = PLANS[key]
    changed = [k for k,use in (("base",slow<6),("wave",min(w1,w2)<6),
                               ("modes",m<6),("cycle",c<6)) if use]
    scale = rms(y).clamp_min(1.e-6)
    def discrepancy(a,b):
        return ((a-b)/scale).abs().square().mean()
    if len(changed)==1 and stem==4 and fusion==2:
        name = changed[0]
        return discrepancy(getattr(p,name)(y),target[name])
    signals = {}
    def capture(k):
        def save(layer,args,out):
            signals[k] = out[0] if isinstance(out,tuple) else out
        return save
    handles = [getattr(p,k).register_forward_hook(capture(k)) for k in changed]
    try:
        anchor,fused = lib(y)
    finally:
        for h in handles:
            h.remove()
    aux = sum(discrepancy(signals[k],target[k]) for k in changed)/len(changed)
    return (aux + .35*discrepancy(anchor,target["anchor"]) +
            .65*discrepancy(fused[:,0],target["fused"]))


def distill(net,key,y,targets,seed,steps):
    params = list(updates(net,key).requires_grad_(True).parameters())
    opt = torch.optim.AdamW(params,lr=.00015,weight_decay=.0001,fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.000003)
    gen = torch.Generator().manual_seed(seed)
    total = y.new_zeros(2,dtype=torch.float32)
    logs = []
    for i in range(steps):
        idx = torch.randint(len(y),(8,),generator=gen).to(y.device)
        opt.zero_grad(set_to_none=True)
        loss = objective(net,key,y[idx],{k:v[idx] for k,v in targets.items()})
        loss.backward()
        norm = nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        total += torch.stack((loss.detach(),norm.detach()))
        if (i+1)%64==0:
            if not total.isfinite().all():
                raise FloatingPointError("Nonfinite waveform alignment")
            logs.append((total/64).tolist())
            print("KD",key,i+1,logs[-1],flush=True)
            total.zero_()
    net.eval().requires_grad_(False)
    return logs
