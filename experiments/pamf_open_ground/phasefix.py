"""Independent packet phase intercept and slope correction before every PAMF branch."""
import torch
from torch import nn
from .virtual import reference

MODES = ('phasefix','slopefix','bothfix')


class Canonical(nn.Module):
    def __init__(self,reader,mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError('Unregistered phase convention')
        self.reader=reader
        self.mode=mode
        k,active,short,_=reference()
        n=torch.arange(256,dtype=torch.float64)
        tones=torch.tensor(k[active].tolist(),dtype=torch.float64)
        coeff=torch.tensor(short[active].tolist(),dtype=torch.complex128)
        phase=(n[:20][None,:,None]-torch.arange(320)[:,None,None]/16.)*tones*(2*torch.pi/80.)
        bank=(torch.exp(1j*phase)*coeff).sum(-1)
        self.register_buffer('templates',bank.to(torch.complex64),persistent=False)
        self.register_buffer('t',(n-119.5).float(),persistent=False)

    @property
    def core(self):
        return self.reader.core

    @property
    def sequence_pool(self):
        return self.reader.sequence_pool

    @property
    def response_projection(self):
        return self.reader.response_projection

    def correct(self,x):
        if x.ndim!=3 or x.shape[1:]!=(2,256):
            raise ValueError('Expected per-record 2 x 256 input')
        z=torch.complex(x[:,0],x[:,1])
        w=z[:,80:160]
        slope=torch.angle((w[:,20:]*w[:,:-20].conj()).sum(-1))/20
        # Both factors are always estimated from the original packet at the same origin.
        derotated=z*torch.exp(-1j*slope[:,None]*self.t)
        cycle=derotated[:,80:160].reshape(-1,4,20).mean(1)
        correlation=cycle@self.templates.conj().T
        best=correlation.abs().argmax(1,keepdim=True)
        intercept=torch.angle(correlation.gather(1,best))
        result=z if self.mode=='phasefix' else derotated
        if self.mode!='slopefix':
            result=result*torch.exp(-1j*intercept)
        return torch.stack((result.real,result.imag),dim=1)

    def features(self,x):
        return self.reader.features(self.correct(x))

    def classify_features(self,z):
        return self.reader.classify_features(z)


TRAIN_ONLY=('views','matched','invariant','relational')


def relation(raw,corrected,n,mode):
    """Same-step raw and deterministic canonical views, one model and one native inference."""
    from . import gap
    from torch.nn import functional as F
    if mode not in TRAIN_ONLY or raw.shape!=corrected.shape or n not in (88,96):
        raise ValueError('Unmatched phase views')
    direct,log=gap.combine(raw,corrected,n,'blend',0)
    a,b=F.normalize(raw,dim=1),F.normalize(corrected,dim=1)
    dist=.5*(a-b).square().sum(1).mean()
    # Compare off-diagonal cosine geometry only, with identical packet order.
    g=a@a.T-b@b.T
    difference=(g.square().sum()-g.diagonal().square().sum())/(len(g)*(len(g)-1))
    if mode=='matched':
        cross,log_cross=gap.combine(raw,corrected,n,'bridge',0)
        loss=.5*(direct+cross)
        log=.5*(log+log_cross)
    elif mode=='invariant':
        loss=direct+.125*dist
    elif mode=='relational':
        loss=direct+.125*difference
    else:
        loss=direct
    return loss,log,torch.stack((dist,difference,direct)).detach()
