"""Single-observation student trained with two independent source-noise draws."""
import torch
import frame_guard as base
from frame_guard import PARENT,grouped,rms,wave_error,align
from frame_phase import Recovery as PhaseRecovery
from panel import MIDPOINT_EDIT_ARMS as KEYS

CONFIG = dict(zip(KEYS,("mid","extrapolate","mid_guarded","extrapolate_guarded"),strict=True))


def group_keys(i):
    if i not in range(len(KEYS)):
        raise ValueError("Unknown midpoint group")
    return (KEYS[i],)


class Recovery(PhaseRecovery):
    def __init__(self,key,backbone,n):
        if key not in CONFIG:
            raise ValueError("Unexpected midpoint recipe")
        super().__init__("SFP2",backbone,n)
        self.key = key


def indices(train):
    if train.shape!=(240,) or train.min()<0 or train.max()>=300 or not (train[1:]>train[:-1]).all():
        raise ValueError("Expected only the four training receivers")
    return (train[:,None]*6+torch.arange(6)).flatten()


@torch.no_grad()
def midpoint(backbone,y,ix):
    if len(y)!=3900 or ix.min()<0 or ix.max()>=1800:
        raise ValueError("Invalid paired source layout")
    return backbone(((y[ix]+y[ix+1800])*.5).to(next(backbone.parameters()).device))


def take(cache,ix):
    keys,values = cache
    pick = ix[:12]
    pos = torch.searchsorted(keys,pick)
    if (len(ix)!=26 or not torch.equal(ix[12:24],pick+1800) or not (ix[24:]>=3600).all()
            or pos.max()>=len(keys) or not torch.equal(keys[pos],pick)):
        raise ValueError("Pair outside source fit partition")
    return values[pos]


def teacher(k,mid,anchor):
    if k not in KEYS or len(mid)!=12 or len(anchor)!=26:
        raise ValueError("Missing source pair or clean control")
    # Map all teacher outputs to the midpoint's phase and unit RMS before extrapolating.
    m = mid/rms(mid)
    a,b = (anchor[:24]/rms(anchor[:24])).chunk(2)
    if k in (KEYS[1],KEYS[3]):
        m = 2*m-.5*(align(a,m)+align(b,m))
    return torch.cat((m,m,anchor[24:]))


def objective(k,*args):
    return base.objective("SFQ3" if k in KEYS[2:] else "SFQ0",*args)
