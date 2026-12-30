"""Same-packet corrections on the aligned PGT2 estimate, with no learned identity template."""
import torch
from torch.nn import functional as F
from consensus import PERIOD, agreement, limit, project, real_gain
from dura_update import reused_map
from inherited import PacketAction, rms

EXTRA = ("CG","CG_REAL","REPEAT","AGREE")
ARMS = ("BASE5","DURA","CYCLE","JOINT","SAFE","WAVE")


def allowed(key):
    if key not in ARMS:
        raise ValueError("unknown physical portfolio")
    if key=="BASE5":
        return [0,1,2,3,4]
    if key=="DURA":
        return [0,1,2,3,4,5,6]
    if key=="CYCLE":
        return [0,1,2,3,4,7]
    return list(range(9))


def repeat_delta(z):
    # Neighbours of the same symbol phase only. Explicit padding avoids end-to-start wrap.
    p=PERIOD[z.size(-1)]
    a,b=z[:,:-p],z[:,p:]
    width=min(p,65)
    if width%2==0:
        width-=1
    def avg(x):
        return F.avg_pool1d(x[:,None],width,1,width//2,count_include_pad=False)[:,0]
    product=b*a.conj()
    corr=torch.complex(avg(product.real),avg(product.imag))
    scale=rms(z)
    mag=corr.abs()
    rotation=corr/mag.clamp_min(1.e-9)
    quality=mag.square()/(avg(a.abs().square())*avg(b.abs().square())+1.e-8*scale.pow(4))
    # Attenuate unrelated symbols and keep strong, coherent innovations small.
    w=((quality-.25)/.65).clamp(0.,1.)
    left=F.pad(w*(rotation*a-b),(p,0))
    right=F.pad(w*(rotation.conj()*b-a),(0,p))
    weight=F.pad(w,(p,0))+F.pad(w,(0,p))
    delta=(left+right)/(1.+weight)
    return limit(project(z,delta),scale,.045)


def corrections(parts,delta):
    _,_,obs,_,_,z=parts
    action=PacketAction(obs,z)
    estimate=z
    for prior in (z,z+.5*delta):
        back=action.adjoint(obs-action(estimate))
        estimate=reused_map(action,prior,estimate,action.variance,back)
    cg=limit(project(z,estimate-z),rms(z),.075)
    repeat=repeat_delta(z)
    # Retain only directions supported by both physical constructions.
    joint=agreement(cg,repeat,rms(z))*.5*(cg+repeat)
    return z+cg,z+real_gain(z,cg),z+repeat,z+joint
