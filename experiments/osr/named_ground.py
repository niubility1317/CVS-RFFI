"""R88-blind verification with two frozen ground-learned PAMF time/PA readouts."""
import numpy as np

from . import named_boundary as edge,named_support as prior,named_views as views,six_response as six
from .six_response import encode
from .named_hull import all_claims,recompute

VERSION='osr-named-ground-1'
SPACE=six.SPACE+'-pamf-time-pa-ground-r124'
ARMS=(*prior.ARMS[:5],'linear_link','pamf_metric','pamf_open')
PRIMARY='pamf_open'
DEPTH=six.DEPTH+1


class Extract:
    branches=ARMS[-2:]

    def __init__(self,folder,device):
        from experiments.pamf_ground.features import load
        self.device=device
        self.nets=[load(folder/(arm+'.npz'),device) for arm in self.branches]

    def __call__(self,raw,restored,encoder):
        import torch
        from experiments.pamf_ground.features import crop,to_tensor,to_numpy
        extra=[]
        def split(iq,recovered):
            mapped,native,z=encoder(iq,recovered)
            grid=z[:,-six.WIDTH:].reshape(len(iq),136,64)
            parts=[]
            with torch.inference_mode():
                for start in range(0,len(grid),64):
                    x=crop(to_tensor(grid[start:start+64],self.device,np.float32),not recovered)
                    parts.append(to_numpy(torch.stack([net(x) for net in self.nets],dim=1),np.float32))
            extra.append(np.concatenate(parts))
            return mapped,native,z
        core=six.extract(raw,restored,split)
        packed=np.stack(extra,axis=1).reshape(len(raw),1,256)
        return np.concatenate((core,np.pad(packed,((0,0),(0,0),(0,64)))),axis=1)


def descriptors(x):
    v=x[:,-1,:256].reshape(len(x),2,2,64)
    return v.transpose(2,0,1,3).reshape(2,len(x),128).astype(float)/np.sqrt(2.)


def grams(q,bank):
    x=q[:,:six.DEPTH]
    primary=six.grams(x,x if q is bank else bank[:,:six.DEPTH])
    a=descriptors(q)
    b=a if q is bank else descriptors(bank)
    return np.concatenate((primary[0],a@b.transpose(0,2,1))),np.concatenate((primary[1],(a*a).sum(2)))


def rules(params,n):
    return params[f'joint_{n}'],params[f'pamf_metric_{n}'],params[f'pamf_open_{n}']


class Ground(views.Views):
    version,depth=VERSION,DEPTH
    kernel=staticmethod(grams)

    def fit_nomination(self):
        n=len(self.x)
        for prefix,item in zip(('proxy','count','six','joint'),views.calibration(self.gram[:6]),strict=True):
            self.params[f'{prefix}_{n}']=item
        self.params[f'pamf_metric_{n}'],self.params[f'pamf_open_{n}']=edge.calibration(self.gram)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for name,size in [('pamf_metric',16),('pamf_open',16)]:
                    key=f'{name}_{n}'
                    if f[key].shape!=(size,) or not np.isfinite(f[key]).all():
                        raise ValueError('Invalid ground calibration')
                    state.params[key]=f[key]
        return state


class Membership(views.Membership):
    version,backend,space,depth=VERSION,Ground,SPACE,DEPTH
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
