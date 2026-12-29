"""Auxiliary cross-domain comparisons confined to the synthetic and labeled training record pairs."""
import torch
from torch.nn import functional as F

MODES=('outrank','stopped','sigonly','jointgap')


def capture(reader,inputs,forward):
    paths=[]
    hook=reader.sequence_pool.output_projection.register_forward_pre_hook(lambda m,i:paths.append(i[0]))
    try:
        z=forward(reader,inputs)
    finally:
        hook.remove()
    if len(paths)!=1 or paths[0].shape!=(len(z),336) or not paths[0].requires_grad:
        raise ValueError('Expected differentiable three-view signatures from the same forward')
    return z,paths[0]


def compare(x,n,stop=False):
    """Match across RX and day. The nearest known prototype competes with the proxy's own."""
    if n not in (88,96) or len(x)!=n+24:
        raise ValueError('Expected paired training episodes with 3 virtual records per side')
    z=F.normalize(x,dim=-1)
    real=z[:n].reshape(2,4,-1,z.shape[1])
    proxy=z[n:].reshape(2,4,3,z.shape[1])
    known=F.normalize(real[:,:,:5].mean(2),dim=-1)
    reference=F.normalize(proxy.mean(2),dim=-1)
    if stop:
        known=known.detach()
    probe=proxy.flip(0)
    # Half squared chord distances via explicit differences, avoiding cancellation near one.
    genuine=.5*(probe-reference[:,:,None]).square().sum(-1)
    negative=.5*(probe[:,:,:,None,:]-known[:,None,None,:,:]).square().sum(-1).amin(-1)
    penalty=torch.log1p(1.5*(genuine+1.e-4)/(negative+1.e-4)).mean()
    return penalty,(genuine<negative).float().mean()


def objective(z,sig,n,mode):
    if mode not in MODES:
        raise ValueError('Unknown feature path')
    a,w=compare(z,n,mode=='stopped')
    b,v=compare(sig,n)
    value={'outrank':a,'stopped':a,'sigonly':b,'jointgap':.5*(a+b)}[mode]
    return value,torch.stack((a,b,w,v)).detach()
