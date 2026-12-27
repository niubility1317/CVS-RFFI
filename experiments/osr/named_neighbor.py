"""R88-compatible absolute matches on the unrecovered branch, before group offsets."""
from functools import cached_property
import numpy as np

from experiments.pamf_phase2_practical.milkr import scalr_local as loc
from . import named_hull as hull,named_views as views,named_support as prior,six_response as six
from . import partial_identity as partial,band_span as band
from .cohort_offset import Offset
from .six_response import encode
from .named_hull import all_claims,recompute

VERSION='osr-named-neighbor-1'
SPACE=six.SPACE+'-s0-neighbor-1'
DEPTH=six.DEPTH+3
ARMS=(*prior.ARMS[:5],'linear_link','free_packet','same_packet')
PRIMARY='same_packet'


def seven(f):
    # SCALR R88 prism.pamf: three paired SIG views, identity, time, frequency and PA.
    v=loc.coordinates(f)
    paired=np.concatenate((v[:,:4],v[:,4:]),axis=2)/np.sqrt(2.)
    return np.concatenate((paired,loc.blocks(f)[:,[2,3,5],:128]),axis=1)


def extract(raw,restored,encoder):
    def process(iq,recovered):
        result=encoder(iq,recovered)
        if not recovered:
            features.append(seven(result[0]))
        return result
    features=[]
    core=six.extract(raw,restored,process)
    extra,=features
    packed=np.pad(extra.reshape(len(raw),-1),((0,0),(0,64))).reshape(len(raw),3,320)
    return np.concatenate((core,packed.astype('f')),axis=1)


def original(q,bank):
    x=q[:,:six.DEPTH]
    return six.grams(x,x if q is bank else bank[:,:six.DEPTH])


def channels(q,bank):
    def split(x):
        native=x[:,-3:].reshape(len(x),-1)[:,:896].reshape(-1,7,128).astype(float)
        # The first 8-bin windows in band_span are the R88 raw-band channel.
        window=next(band.windows(x[:,band.DEPTH-4:band.DEPTH-2]))
        return native,window.transpose(1,0,2)
    a,p=split(q)
    b,r=(a,p) if q is bank else split(bank)
    raw=(abs(p@r.conj().transpose(0,2,1))**4).mean(0)
    return np.concatenate((raw[None],loc.affinity(a,b)),axis=0)


def centered(g):
    """Off-diagonal U-centering used in the frozen R88 native branch."""
    n=g.shape[-1]
    a=g.copy()
    i=np.arange(n)
    a[...,i,i]=0.
    s=a.sum(-1,keepdims=True)
    a-=(s+s.swapaxes(-2,-1)-s.sum(-2,keepdims=True)/(n-1))/(n-2)
    a[...,i,i]=0.
    return a.reshape(-1,n*n)


def weights(g,k):
    size=g.shape[-1]
    if size%k or g.shape!=(7,size,size) or size<2*k or k<2 or not np.isfinite(g).all():
        raise ValueError('Expected seven complete within-registration kernels')
    a=centered(g)
    a/=np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1.e-12)
    y=np.arange(size)//k
    t=centered((y[:,None]==y[None]).astype(float))
    strength=(a@t.T).ravel()/np.linalg.norm(t)
    w=np.maximum(np.linalg.solve(a@a.T+np.eye(7),strength),0.)
    return .5*(w/w.sum() if w.sum()>0 else np.full(7,1./7))+.5/7.


def matches(cross,w,k):
    if cross.ndim!=3 or cross.shape[0]!=8 or cross.shape[2]%k or not np.isfinite(cross).all():
        raise ValueError('Expected aligned raw and native packet similarities')
    raw=cross[0]
    latent=np.tensordot(w,cross[1:],axes=1)
    def peak(g):
        return g.reshape(len(g),-1,k).max(2)
    return np.stack((peak(raw)*peak(latent),peak(raw*latent)),axis=1)


def rules(params,n):
    return params[f'joint_{n}'],params[f'free_packet_{n}'],params[f'same_packet_{n}']


class Neighbor(views.Views):
    version,depth=VERSION,DEPTH
    kernel=staticmethod(original)

    @cached_property
    def links(self):
        return channels(self.bank,self.bank)

    def fit_nomination(self):
        super().fit_nomination()
        n=len(self.x)
        self.params[f'native_{n}']=weights(self.links[1:],5)
        def held(s,probes,bank,cross,diag):
            # Exclude the held device and probe positions before learning view weights.
            w=weights(self.links[1:,s][:,:,s],4)
            return matches(self.links[:,probes][:,:,s],w,4)
        self.params[f'free_packet_{n}'],self.params[f'same_packet_{n}']=hull.calibration(self.gram,held)

    def full(self,q):
        history,h,w=Offset.trace(self,q)
        z=partial.responses(self.models,*self.kernel(q,self.bank))
        extra=matches(channels(q,self.bank),self.params[f'native_{len(self.x)}'],5)
        return self.combine(history,h,z),h,w,np.concatenate((z,extra),axis=1)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for name,size in [('native',7),('free_packet',16),('same_packet',16)]:
                    key=f'{name}_{n}'
                    if f[key].shape!=(size,) or not np.isfinite(f[key]).all():
                        raise ValueError('Invalid packet match calibration')
                    state.params[key]=f[key]
        return state


class Membership(views.Membership):
    version,backend,space,depth=VERSION,Neighbor,SPACE,DEPTH
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
