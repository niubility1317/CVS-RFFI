"""Centered envelope-dependent AM and PM probes of the frozen PAMF representation."""
import numpy as np

from experiments.pamf_phase2_practical import phase_orbit
from . import named_boundary as edge,named_support as prior,named_views as views,six_response as six
from .named_hull import all_claims,recompute

VERSION='osr-named-sensitivity-1'
SPACE=six.SPACE+'-envelope-tangent-1'
ARMS=(*prior.ARMS[:5],'linear_link','amplitude_slope','phase_slope')
PRIMARY='phase_slope'
STEP=1./16
WIDTHS=(160,160,160,160,112,112,112)
WIDTH=sum(WIDTHS)
ROWS=(4*WIDTH+319)//320
DEPTH=six.DEPTH+ROWS


def perturb(iq):
    if iq.ndim!=3 or iq.shape[1:]!=(2,256) or not np.isfinite(iq).all():
        raise ValueError('Expected one WiSig observation per row')
    z=iq[:,0].astype(float)+1j*iq[:,1]
    power=abs(z)**2
    energy=power.mean(1,keepdims=True)
    if (energy<1.e-16).any():
        raise ValueError('Zero packet power')
    r=power/energy
    u=(r-1.)/(r+1.)
    u=u-(r*u).mean(1,keepdims=True)
    actions=[]
    for sign in (1.,-1.):
        a=z*(1.+sign*STEP*u)
        actions.append(a*np.sqrt(energy/(abs(a)**2).mean(1,keepdims=True)))
    for sign in (1.,-1.):
        actions.append(z*np.exp(sign*1j*STEP*u))
    aug=np.concatenate(actions,axis=0)
    return np.stack((aug.real,aug.imag),axis=1).astype('f')


def slopes(features):
    """Only the C8 mean of native neural blocks, excluding FFT, logits and phase SD."""
    blocks=[features[k] for k in ('z_id','t_emb','f_emb','pa_local')]
    blocks.extend(np.split(features['sig_views'],3,axis=1))
    pieces=[]
    for x,width in zip(blocks,WIDTHS,strict=True):
        if x.ndim!=2 or x.shape[1]!=2*width or len(x)%4 or not np.isfinite(x).all():
            raise ValueError('Expected paired C8 block moments for both directions')
        v=x[:,:width].astype(float).reshape(2,2,-1,width)
        g=(v[:,0]-v[:,1])/(2.*STEP)
        pieces.append(g/np.maximum(np.linalg.norm(g,axis=-1,keepdims=True),1.e-8))
    return np.concatenate(pieces,axis=-1).transpose(1,0,2).reshape(len(x)//4,2*WIDTH)


def encode(reader,iq,device,batch):
    f,core=six.encode(reader,iq,device,batch)
    probes,_=phase_orbit.extract(reader,perturb(iq),device,None,batch,
                               aggregate=phase_orbit.eighth_moments,phase_eighths=True,fast_transfer=True)
    return f,np.column_stack((core,slopes(probes).astype('f')))


def extract(raw,restored,encoder):
    extra=[]
    def split(iq,recovered):
        mapped,native,z=encoder(iq,recovered)
        extra.append(z[:,-2*WIDTH:])
        return mapped,native,z[:,:-2*WIDTH]
    core=six.extract(raw,restored,split)
    packed=np.pad(np.column_stack(extra),((0,0),(0,ROWS*320-4*WIDTH))).reshape(len(raw),ROWS,320)
    return np.concatenate((core,packed.astype('f')),axis=1)


def descriptors(x):
    v=x[:,-ROWS:].reshape(len(x),-1)[:,:4*WIDTH].reshape(len(x),2,2,WIDTH)
    return v.transpose(2,0,1,3).reshape(2,len(x),-1).astype(float)/np.sqrt(2*len(WIDTHS))


def grams(q,bank):
    x=q[:,:six.DEPTH]
    primary=six.grams(x,x if q is bank else bank[:,:six.DEPTH])
    a=descriptors(q)
    b=a if q is bank else descriptors(bank)
    return np.concatenate((primary[0],a@b.transpose(0,2,1))),np.concatenate((primary[1],(a*a).sum(2)))


def rules(params,n):
    return params[f'joint_{n}'],params[f'amplitude_slope_{n}'],params[f'phase_slope_{n}']


class Sensitivity(views.Views):
    version,depth=VERSION,DEPTH
    kernel=staticmethod(grams)

    def fit_nomination(self):
        n=len(self.x)
        for prefix,item in zip(('proxy','count','six','joint'),views.calibration(self.gram[:6]),strict=True):
            self.params[f'{prefix}_{n}']=item
        self.params[f'amplitude_slope_{n}'],self.params[f'phase_slope_{n}']=edge.calibration(self.gram)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for name,size in [('amplitude_slope',16),('phase_slope',16)]:
                    key=f'{name}_{n}'
                    if f[key].shape!=(size,) or not np.isfinite(f[key]).all():
                        raise ValueError('Invalid sensitivity calibration')
                    state.params[key]=f[key]
        return state


class Membership(views.Membership):
    version,backend,space,depth=VERSION,Sensitivity,SPACE,DEPTH
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
