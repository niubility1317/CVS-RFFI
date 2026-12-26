"""Two matched source-trained RF descriptors. The R42 classifier is never modified."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_phase2_practical.fast_transfer import to_tensor,to_numpy
from .gallery import views,Library
from .expansion import mixture,innovation,advance,evidence
from .verifier import unit

VERSION = 'osr-channel-repr-1'
PRIMARY = 'joint_guard'
ARMS = ('sup','invariant','sup_mix','joint_mix','joint_peak','same_device','joint_guard','joint_keep')


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(nn.Conv1d(7,32,7,padding=3),nn.GroupNorm(4,32),nn.SiLU(),
            nn.Conv1d(32,48,5,stride=2,padding=2),nn.GroupNorm(6,48),nn.SiLU(),
            nn.Conv1d(48,64,5,stride=2,padding=2),nn.GroupNorm(8,64),nn.SiLU(),
            nn.Conv1d(64,64,5,stride=2,padding=2),nn.GroupNorm(8,64),nn.SiLU(),
            nn.AdaptiveAvgPool1d(8),nn.Flatten(),nn.Linear(512,64))

    def forward(self,z):
        z = z/z.square().sum(1).mean(1)[:,None,None].clamp_min(1e-8).sqrt()
        a,b = z.unbind(1)
        parts = [a.square()+b.square()]
        for lag in (1,4,20):
            c,d = F.pad(a[:,:-lag],(lag,0)),F.pad(b[:,:-lag],(lag,0))
            parts.extend((a*c+b*d,b*c-a*d))
        return self.model(torch.stack(parts,1))


def loss(h,y):
    z = F.normalize(h,dim=1)
    n = len(h)
    other = ~torch.eye(n,dtype=torch.bool,device=h.device)
    pos = (y[:,None]==y)&other
    sim = z@z.T/.12
    contrast = (torch.logsumexp(sim.masked_fill(~other,-torch.inf),1) -
                (sim*pos).sum(1)/pos.sum(1)).mean()
    clean,sat = h.chunk(2)
    invariant = (clean-sat).square().mean()
    variance = (1.-(h.var(0)+1e-4).sqrt()).relu().mean()
    center = h-h.mean(0)
    cov = center.T@center/(n-1)
    redundancy = (cov-torch.diag(cov.diag())).square().sum()/h.shape[1]
    return contrast,invariant,variance,redundancy


def fit(clean,sat,y,rx,day,cfg,folder):
    """Indices, initialization and steps are identical; only the auxiliary loss changes."""
    torch.manual_seed(cfg['repr_seed'])
    rng = np.random.default_rng(cfg['repr_seed'])
    source = np.flatnonzero(rx!=8)
    pool = [source[y[source]==label] for label in range(6)]
    if len(source)!=1728 or any(len(row)!=288 for row in pool):
        raise ValueError('Source balance mismatch')
    import copy
    primary = Encoder().cuda()
    networks = [copy.deepcopy(primary),primary]
    opt = torch.optim.AdamW([p for net in networks for p in net.parameters()],lr=.001,weight_decay=.005)
    a,b = [to_tensor(v,'cuda:0',np.float32) for v in (clean,sat)]
    labels = torch.arange(6,device='cuda:0').repeat_interleave(12).repeat(2)
    hist = []
    for step in range(cfg['steps']):
        ids = np.concatenate([rng.choice(row,12,replace=False) for row in pool])
        ix = torch.tensor(ids.tolist(),device='cuda:0')
        batch = torch.cat((a[ix],b[ix]))
        opt.zero_grad(set_to_none=True)
        parts = [loss(model(batch),labels) for model in networks]
        sup,align,var,cov = parts[1]
        total = parts[0][0]+sup+align+var+.04*cov
        if not torch.isfinite(total):
            raise FloatingPointError('Nonfinite representation loss')
        total.backward()
        opt.step()
        hist.append([float(v.detach()) for measures in parts for v in measures])
        if (step+1)%200==0:
            print('REPRESENTATION_STEP',step+1,hist[-1],flush=True)
    with (folder/'encoder.pt').open('xb') as f:
        torch.save([m.state_dict() for m in networks],f)
    # Held-source cross-day nearest gallery diagnostic, not used to select weights.
    reference = np.concatenate([np.flatnonzero((rx==8)&(day==1)&(y==j))[:5] for j in range(6)])
    evaluation = np.flatnonzero((rx==8)&(day!=1))
    accuracies = []
    for net in networks:
        with torch.inference_mode():
            codes = to_numpy(net.eval()(b[torch.tensor(np.r_[reference,evaluation].tolist(),device=b.device)]),np.float32)
        centers = unit(unit(codes[:30]).reshape(6,5,64).mean(1))
        accuracies.append(float(((codes[30:]@centers.T).argmax(1)==y[evaluation]).mean()))
    return hist,dict(training_rows=len(source),held_rows=432,held_support=len(reference),
                    held_queries=len(evaluation),held_accuracy=accuracies,
                    parameters_each=sum(p.numel() for p in primary.parameters()))


class Extract:
    def __init__(self,folder,device='cuda:0'):
        self.nets = [Encoder().to(device).eval() for _ in range(2)]
        self.device = device
        states = torch.load(folder/'encoder.pt',map_location=device,weights_only=True)
        for net,state in zip(self.nets,states,strict=True):
            net.load_state_dict(state,strict=True)

    def __call__(self,mapped,orbit,iq):
        extra = []
        with torch.inference_mode():
            for i in range(0,len(iq),64):
                x = to_tensor(iq[i:i+64],self.device,np.float32)
                extra.append(to_numpy(torch.stack([m(x) for m in self.nets],1),np.float32))
        codes = unit(np.concatenate(extra))
        return np.concatenate([views(mapped,orbit),np.pad(codes,((0,0),(0,0),(0,256)))],1)


def matches(lib,centers,q):
    native = evidence(lib,q[:,:16])
    cos = np.einsum('nvd,cvd->ncv',q[:,16:],centers)
    # Spherical match evidence; the support library supplies the concentration.
    plain,rich = cos[:,:,0],cos[:,:,1]
    return plain,rich,native


def combine(plain,rich,native,temp):
    a,b = plain/temp[0],rich/temp[1]
    sup = .5*(a+native)
    joint = .5*(b+native)
    return np.column_stack([mixture(a),mixture(b),mixture(sup),mixture(joint),
                            joint.max(1),mixture(joint)-.5*np.abs(mixture(b)-mixture(native))]),joint


class Representation:
    def __init__(self,x,counts,cuts):
        self.x,self.counts,self.cuts = x,counts,cuts
        self.banks = [(Library(x[:n,:,:16]),unit(x[:n,:,16:].mean(1))) for n in counts]

    @classmethod
    def register(cls,batch,previous=None):
        b = unit(batch)
        if b.ndim!=4 or b.shape[1:]!=(5,18,320) or not len(b):
            raise ValueError('Expected registered 18-view block')
        x,counts,old = (b,[],[]) if previous is None else (np.concatenate([previous.x,b]),previous.counts,previous.cuts.tolist())
        folds = []
        for i in range(5):
            left = np.delete(x,i,axis=1)
            folds.append(matches(Library(left[:,:,:16]),unit(left[:,:,16:].mean(1)),x[:,i]))
        plain,rich,native = [np.concatenate(p) for p in zip(*folds)]
        c = len(x)
        impostor = np.tile(~np.eye(c,dtype=bool),(5,1))
        temp = [max(np.std(z[impostor]),1e-5)/max(np.std(native[impostor]),.1) for z in (plain,rich)]
        summary,joint = combine(plain,rich,native,temp)
        limit = 0.
        if counts:
            cut = counts[-1]
            d,_ = innovation(joint[np.tile(np.arange(c)<cut,5)],cut)
            limit = np.quantile(d,.98,method='higher')
        return cls(x,counts+[c],np.asarray(old+[np.r_[np.quantile(summary,.05,axis=0),temp,limit].tolist()]))

    def scores(self,q):
        q = unit(q)
        for i,(lib,centers) in enumerate(self.banks):
            values,joint = combine(*matches(lib,centers,q),self.cuts[i,6:8])
            values -= self.cuts[i,:6]
            now = values[:,3]
            if i==0:
                guard = keep = now
            else:
                d,win = innovation(joint,self.counts[i-1])
                guard = advance(guard,now,win,d-self.cuts[i,8],'conditional')
                keep = advance(keep,now,win,d-self.cuts[i,8],'additive')
        return np.column_stack([values,guard,keep]),joint

    def verify_one(self,feature,candidate,arm=PRIMARY):
        if not 0<=candidate<len(self.x):
            raise ValueError('Unknown candidate')
        score,h = self.scores(feature[None])
        s = float(score[0,ARMS.index(arm)])
        return dict(candidate=int(candidate),accepted=s>=0,margin=s,evidence=h[0].tolist(),version=VERSION)

    def save(self,path):
        with Path(path).open('xb') as f:
            np.savez(f,version=VERSION,support=self.x,counts=self.counts,cuts=self.cuts)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f['version'])!=VERSION or f['counts'][-1]!=len(f['support']):
                raise ValueError('Wrong representation state')
            return cls(f['support'],f['counts'].tolist(),f['cuts'])
