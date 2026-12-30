"""L-only virtual outsiders competing against the actual six WiSig support centroids."""
import numpy as np
import torch
from torch.nn import functional as F

from . import virtual
from .source import require

RADIO=2026123050
DRAW=2026123150
MATRIX={"mix0":[0,0,0,0],"ex432":[432,1728,0.006,0],"ex108":[108,1728,0.006,0],"ex6":[6,1728,0.006,0],"ex864":[864,1728,0.006,0],"few432":[432,36,0.006,0],"push432":[432,1728,0.018,0],"safe432":[432,1728,0.006,0.006]}
COLUMNS=['outsider_softplus','outsider_hit','outsider_pressure','outsider_max',
         'correct_shortfall','direct_loss']
WIDTH=864


def profiles(n,seed=RADIO):
    # The same fixed post-equalization TX directions as the earlier source proxy.
    k,keep,short,long=virtual.reference()
    def difference(a,b):
        return a[keep]/short[keep]-b[keep]/long[keep]
    iq=difference(short[::-1].conj(),long[::-1].conj())
    pa=difference(virtual.nonlinear(short,3),virtual.nonlinear(long,3))
    axes=np.stack([iq,pa,pa*np.exp(-2j*np.pi*k[keep]/80)])
    axes-=axes.mean(1,keepdims=True)
    axes/=np.linalg.norm(axes,axis=1,keepdims=True)
    rng=np.random.default_rng(seed)
    ab=rng.standard_normal((n,3,2))
    p=(ab[:,:,0]+1j*ab[:,:,1])@axes
    return k[keep],p/np.linalg.norm(p,axis=1,keepdims=True)


def design(plan,n,count):
    require(len(plan)==5550 and n in (36,1728) and 0<count<=WIDTH and count%6==0,
            'Invalid source exposure budget')
    rng=np.random.default_rng(DRAW)
    ids=[];residual=[]
    # A common ordered 864-draw template across sample-count arms.
    for _ in plan:
        ix=np.stack([rng.permutation(288)[:144] for _ in range(6)],axis=1)%(n//6)
        d=rng.integers(60,size=WIDTH)
        ids.append((ix[:count//6]*6+np.arange(6)).reshape(-1))
        residual.append(d[:count])
    return np.stack(ids),np.stack(residual)


class OutsiderBank:
    def __init__(self,source,noisy,plan,n,count):
        x,order,_,_,physical_ids=source
        require(len(x)==len(physical_ids)==6300 and order.shape==(15,6,70)
                and noisy.shape==(6,15,6,2,5,2,256),'Only labeled F0 training packets')
        device=noisy.device
        self.plan=plan
        self.count=count
        def put(x):
            return torch.utils.dlpack.from_dlpack(np.ascontiguousarray(x)).to(device)
        # Build identity offsets from the labeled clean preamble response alone.
        clean=put(x[order.ravel()]).reshape(15,6,70,2,256)
        clean=virtual.normalize(torch.complex(clean[...,0,:],clean[...,1,:]))
        cell=clean.mean(2)
        center=cell.mean(1)
        bins,code=profiles(n)
        phase=torch.arange(200,device=device)[:,None]*put(bins)[None,:]*(2*torch.pi/80.)
        basis=torch.polar(torch.ones_like(phase),phase)
        window=(torch.minimum(torch.arange(200,device=device),torch.arange(199,-1,-1,device=device))/20.).clamp(max=1)
        tones=center[:,20:180]@basis[20:180].conj()/160
        offsets=(cell-center[:,None])[:,:,20:180]@basis[20:180].conj()/160
        scale=((offsets@basis.T)*window).abs().square().sum(-1).div(256).mean().sqrt()
        require(bool(torch.isfinite(scale)) and float(scale)>1.e-7,'Unobservable TX displacement')
        shape=put(code.astype(np.complex64))
        waves=(shape[None]*tones[:,None])@basis.T
        self.delta=scale*virtual.normalize(F.pad(waves*window,(0,56)))
        # Same L_s channel pool as the positive probes. Do not relabel a packet:
        # remove its device mean and add a virtual identity with independent parent.
        actual=virtual.normalize(torch.complex(noisy[...,0,:],noisy[...,1,:]))
        actual=actual.reshape(6,15,6,10,256)
        cell=actual.mean(3)
        self.center=cell.mean(2,keepdim=True)
        self.family=.75*(cell-self.center)
        self.residual=(actual-cell[:,:,:,None]).flatten(2,3)
        ix,donors=design(plan,n,count)
        self.ids=put(ix)
        self.donors=put(donors)
        groups=np.asarray([int(v[0])*15+int(v[2]) for v in plan])[:,None]
        keys=(groups*n+ix)*60+donors
        self.info=dict(kind='L_response',profile_seed=RADIO,draw_seed=DRAW,
                       profiles=n,active_profiles=int(np.unique(ix).size),steps=len(plan),
                       count=count,exposures=int(ix.size),unique_recipes=int(np.unique(keys).size),
                       per_family=np.bincount(ix.ravel()%6,minlength=6).tolist(),
                       scale=float(scale),source_records=6300,residual_records=5400)
        require(self.info['active_profiles']==n,'Unexposed profiles')

    def batch(self,i):
        scene,_,d,*_=self.plan[i]
        who=self.ids[i]
        z=self.center[scene,d]+self.family[scene,d,who%6]+self.delta[d,who]
        y=virtual.normalize(z+self.residual[scene,d,self.donors[i]])
        return torch.stack((y.real,y.imag),dim=1)


def objective(z,tau,weight,protect):
    gallery=F.normalize(F.normalize(z[:30],dim=1).reshape(6,5,-1).mean(1),dim=1)
    known=(F.normalize(z[30:48],dim=1)@gallery.T).reshape(6,3,6)
    genuine=known.diagonal(dim1=0,dim2=2).T
    correct=genuine==known.amax(-1)
    keep=(40.*F.relu(tau-genuine)*correct).mean()
    # Decouple negative reduction from the relative sizes of U, L and the proxy set.
    best=(F.normalize(z[90:],dim=1)@gallery.detach().T).amax(1)
    x=40.*(best-tau)
    out=F.softplus(x).mean()
    total=weight*out+protect*keep
    stats=torch.stack((out,(x>=0).float().mean(),x.sigmoid().mean(),best.mean(),keep,total))
    return total,stats.detach()
