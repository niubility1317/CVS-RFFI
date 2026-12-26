"""Paired, interleaved short-period representation learning for independent membership."""
import copy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_phase2_practical.fast_transfer import to_tensor,to_numpy
from . import spectral,window
from .portable import Membership as BaseMembership
from .response import episodes,optimize_pair


SPACE = 'pamf-f0-2701-r69-stf-twins-v1'
VERSION = 'osr-stf-twins-1'
ARMS = ('quartet','peak_event','twins_only','only_event','known_twins','known_event',
        'open_twins','open_event')
PRIMARY = 'open_event'
DEPTH = 65


def views(iq):
    if iq.ndim!=3 or iq.shape[1:]!=(2,256) or not np.isfinite(iq).all():
        raise ValueError('Expected finite IQ packets')
    z = iq[:,0,20:180].astype(float)+1j*iq[:,1,20:180]
    x = z.reshape(-1,4,2,20).transpose(0,2,1,3)
    rms = (abs(x)**2).mean((2,3),keepdims=True)**.5
    if (rms<1e-8).any():
        raise ValueError('Empty short-period view')
    x = x/rms
    # Both products remain inside a single parity. No sample from the other view.
    local = np.zeros_like(x)
    local[:,:,:,1:] = x[:,:,:,1:]*x[:,:,:,:-1].conj()
    across = np.zeros_like(x)
    across[:,:,1:] = x[:,:,1:]*x[:,:,:-1].conj()
    parts = (abs(x)**2,local.real,local.imag,across.real,across.imag)
    return np.stack(parts,axis=2).reshape(len(x),2,5,80).astype(np.float32)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(5,32,5,padding=2),nn.GroupNorm(4,32),nn.SiLU(),
            nn.Conv1d(32,48,5,stride=2,padding=2),nn.GroupNorm(6,48),nn.SiLU(),
            nn.Conv1d(48,64,5,stride=2,padding=2),nn.GroupNorm(8,64),nn.SiLU(),
            nn.Flatten(),nn.Linear(64*20,48))

    def forward(self,x):
        return self.layers(x)


def redundancy(a,b):
    def standardize(u):
        # Training rows are grouped by (receiver,day). This step is never used at inference.
        t = u.reshape(12,12,-1)
        v = (t-t.mean(1,keepdim=True)).reshape(144,-1)
        return v/torch.sqrt(v.square().mean(0)+1e-4)
    r = standardize(a).T@standardize(b)/len(a)
    d = r.diagonal()
    alignment = (1.-d).square().mean()
    off = (r-torch.diag(d)).square().sum()/len(d)
    return alignment+.01*off,alignment,off


def schedule(rx,day,seed,epochs):
    rng = np.random.default_rng(seed)
    cells = np.stack([np.flatnonzero((rx==r)&(day==d)) for r in [1,3,4,6] for d in (1,2,3)])
    if cells.shape!=(12,144) or len(rx)!=1728 or epochs%2:
        raise ValueError('Unbalanced source episodes or incomplete paired cycle')
    for epoch in range(epochs):
        if epoch%2==0:
            known,extra = [np.stack([rng.permutation(v) for v in cells]).reshape(12,12,12)
                           for _ in range(2)]
        for j in range(12):
            full = known[:,j]
            half = slice(0,6) if epoch%2==0 else slice(6,12)
            outside = np.column_stack((full[:,half],extra[:,j,half]+len(rx)))
            yield full.ravel(),outside.ravel(),rng.integers(0,2,144)


def train(known,outside,rx,day,seed,epochs,folder,device='cuda:0'):
    start = perf_counter()
    torch.manual_seed(seed)
    signals = [np.concatenate((views(r),views(g)),axis=1) for r,g in (known,outside)]
    bank = to_tensor(np.concatenate(signals),device,np.float32)
    net = Encoder().to(device)
    models = nn.ModuleList([net,copy.deepcopy(net)])
    optimizer = torch.optim.AdamW(models.parameters(),lr=.001,weight_decay=.005)
    totals = np.zeros((2,3))
    used = np.zeros((2,len(bank)),int)
    history = []
    for step,(ix,jx,side) in enumerate(schedule(rx,day,seed,epochs),1):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for j,rows in enumerate((ix,jx)):
            used[j,rows] += 1
            row = to_tensor(rows,device,np.int64)
            parity = to_tensor(side,device,np.int64)
            a,b = models[j](torch.cat((bank[row,parity],bank[row,3-parity]))).chunk(2)
            losses.append(torch.stack(redundancy(a,b)))
        stats = torch.stack(losses)
        if not torch.isfinite(stats).all():
            raise FloatingPointError('Non-finite twin loss')
        stats[:,0].sum().backward()
        optimizer.step()
        totals += to_numpy(stats,np.float64)
        if step%12==0:
            history.append((totals/12).tolist())
            totals.fill(0)
            if step==12 or step%96==0:
                print('TWINS',step,history[-1],flush=True)
    if not (np.all(used[0,:1728]==epochs) and not used[0,1728:].any() and np.all(used[1]==epochs//2)):
        raise RuntimeError('Physical exposure mismatch')
    state = {k:to_numpy(v,np.float32) for k,v in models.state_dict().items()}
    if not all(np.isfinite(v).all() for v in state.values()):
        raise ValueError('Non-finite final encoder')
    with (folder/'encoders.npz').open('xb') as f:
        np.savez(f,space=SPACE,**state)
    return dict(steps=step,epochs=epochs,seed=seed,seconds=perf_counter()-start,
                parameters_per_model=sum(p.numel() for p in net.parameters()),
                exposure=used.reshape(2,2,-1).sum(2).tolist(),
                trace_columns=['total','diagonal','off_diagonal'],trace=history)


class Extract:
    space = SPACE

    def __init__(self,folder,device='cuda:0'):
        self.device = device
        self.models = nn.ModuleList([Encoder(),Encoder()]).to(device).eval()
        with np.load(Path(folder)/'encoders.npz',allow_pickle=False) as a:
            if str(a['space'])!=self.space:
                raise ValueError('Wrong twin model')
            weights = {k:to_tensor(a[k],device,np.float32) for k in a.files if k!='space'}
        self.models.load_state_dict(weights,strict=True)

    @torch.no_grad()
    def representations(self,raw,restored):
        bank = np.concatenate((views(raw),views(restored)),axis=1)
        parts = []
        for start in range(0,len(raw),128):
            v = to_tensor(bank[start:start+128],self.device,np.float32).reshape(-1,5,80)
            blocks = []
            for net in self.models:
                z = F.normalize(net(v),dim=1).reshape(-1,4,48)
                blocks.append(torch.cat((z,F.normalize(z.mean(1,keepdim=True),dim=2)),dim=1))
            parts.append(to_numpy(torch.cat(blocks,dim=1),np.float32))
        return np.concatenate(parts)

    def __call__(self,raw,restored,encoder):
        prior = spectral.extract(raw,restored,encoder)
        z = self.representations(raw,restored)
        return np.concatenate((prior,np.pad(z,((0,0),(0,0),(0,272)))),axis=1)


def measurements(q,x):
    plain,gaps = spectral.measurements(q[:,:55],x[:,:,:55])
    a,b = q[:,55:,:48].astype(float),x[:,:,55:,:48].astype(float)
    dot = np.einsum('nvd,ckvd->nckv',a,b,optimize=True)
    avg = dot.mean(2)
    scatter = np.maximum(1.-(b.mean(1)**2).sum(2),0.)
    extra = np.stack((avg,dot.max(2),(1.-avg)/(.03+scatter)),axis=-1)
    return np.concatenate((plain,extra.reshape(len(q),len(x),30)),axis=2),gaps


def source_fit(x,rx,day,y,table):
    if table.shape!=(4,139):
        raise ValueError('Frozen quartet table required')
    z,target,_ = episodes(x,rx,day,y,measure=measurements)
    true = target[:,None]==np.arange(6)
    weight = np.where(true,.5,.1)/len(target)
    result = np.zeros((4,169))
    result[0,:138],result[0,-1] = table[3,:138],table[3,-1]
    info = {}
    groups = [np.arange(153,168),np.arange(153),np.r_[0:138,153:168]]
    for j,ix in enumerate(groups,1):
        result[j],info[ARMS[j*2]] = optimize_pair(z,ix,true,weight)
    return dict(table=result),info


def heads(q,x,params):
    z,_ = measurements(q,x)
    w = params['table']
    scores = z@w[:,:-1].T+w[:,-1]
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite twin matching scores')
    return np.moveaxis(scores,-1,0)


class Twins(window.Windows):
    depth,width,version = DEPTH,169,VERSION
    predict = staticmethod(heads)


class Membership(BaseMembership):
    space,version,depth,arms,primary,backend = SPACE,VERSION,DEPTH,ARMS,PRIMARY,Twins

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
