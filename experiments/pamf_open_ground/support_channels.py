"""Mixed support channels for the same L records and the same constructed radios."""
import numpy as np
import torch

from . import boundary
from .source import require, simulate
from .worker import SCENES, array

DRAW=2027010190
PLANS={"sOnly":["phase10","original","joint"],"pVirtual":["phaseSpread","virtual","joint"],"pPair":["phaseSpread","both","joint"],"sPair":["phase10","both","joint"],"pDual":["phaseSpread","original","paired"],"sDual":["phase10","original","paired"],"pBoth":["phaseSpread","both","paired"],"sBoth":["phase10","both","paired"]}


def assignments(shape,seed):
    """The five slots of a gallery reference have five different practical conditions."""
    require(shape[-1]==5,'Expected five distinct reference packets')
    return np.random.default_rng(seed).random((*shape[:-1],6)).argsort(-1)[...,:5]


def process(x,rx,day,keys,slots,channel_seed):
    shape=slots.shape
    clean=x.reshape(-1,2,256)
    require(len(clean)==len(rx)==len(day)==len(keys)==slots.size and slots.min()==0
            and slots.max()==5,'Source reference and scene mismatch')
    y=np.empty_like(clean,dtype=np.float32)
    for j,sc in enumerate(SCENES[1:]):
        take=np.flatnonzero(slots.ravel()==j)
        y[take]=simulate(clean,take,rx,day,keys,sc,training_seed=channel_seed)
    require(np.isfinite(y).all(), 'Nonfinite registered observation')
    return np.ascontiguousarray(y.reshape(*shape,2,256))


def real_support(source,device):
    x,order,rx,day,ids=source
    require(order.shape==(15,6,70) and len(x)==len(ids)==6300,'Only the original L roles')
    # Preserve all positions selected by boundary.real_bank, including both groups of five.
    records=np.stack([order[:,:,p].reshape(15,6,2,5) for p in boundary.slots()])
    ix=records.ravel()
    result=process(x[ix],rx[ix],day[ix],[ids[i] for i in ix],assignments(records.shape,DRAW),
                   boundary.RADIO_SEED)
    return torch.utils.dlpack.from_dlpack(result).to(device)


def virtual_support(clean,source,donors,channel_seed):
    x,order,rx,day,ids=source
    require(len(x)==len(ids)==6300 and order.shape==(15,6,70)
            and donors.shape==(15,1728,5) and tuple(clean.shape)==(15,1728,5,2,256),
            'Expected matched virtual L supports')
    take=np.take_along_axis(order.reshape(15,420),donors.reshape(15,-1),axis=1).ravel()
    keys=[f'{ids[i]}:virtual-support:{(j//5)%1728}:{j%5}' for j,i in enumerate(take)]
    result=process(array(clean),rx[take],day[take],keys,assignments(donors.shape,DRAW+1),channel_seed)
    return torch.utils.dlpack.from_dlpack(result).to(clean.device)
