"""Source-only regression of packet-dependent TC1 and edit gains."""
import torch
from torch import nn
from torch.nn import functional as F

import btl1_residual as base
from panel import BTL_ADAPTIVE_ARMS as KEYS
from sfx5_mobile import phase_fit, rms

PARENT = base.PARENT
BASIS = 4
FEATURES = 64+4+6+1
CONFIG = dict(zip(KEYS,(
    (key,alpha,1.4,mix)
    for key in base.KEYS[1::3]
    for alpha in (1.,1.12)
    for mix in (.5,1.,1.5)
),strict=True))


def group_keys(group):
    if group not in range(8):
        raise ValueError("Unknown compact fit")
    return KEYS[6*group:6*group+6]


def packet(model,y):
    initial,logit = model.core.observe(y)
    out,obs,z,edits,h = model.run(y,initial,logit)
    # Predictor inputs are all available in a single forward, even at batch size one.
    return packet_features(initial,logit,out,obs,z,edits,h)


def packet_features(initial,logit,out,obs,z,edits,h):
    vectors = torch.stack((obs-initial,z-obs,edits[:,0],edits[:,1]),1)
    scale = rms(out)
    t = vectors/scale[:,None]
    gram = torch.bmm(t,t.conj().transpose(1,2)).real/out.shape[1]
    level = gram.diagonal(dim1=1,dim2=2).clamp_min(1.e-10).sqrt()
    i,j = torch.triu_indices(BASIS,BASIS,offset=1,device=out.device)
    correlation = gram[:,i,j]/(level[:,i]*level[:,j])
    x = torch.cat((h.mean(1),level.log()*.25,correlation,logit.softmax(1)[:,1:]),1)
    return out,vectors,x,gram


def render(packet_data,layer,recipe):
    out,dirs,x,_ = packet_data
    _,alpha,beta,mix = recipe
    bias = x.new_tensor((0.,alpha-1.,beta-1.,beta-1.))
    shift = layer(x).clamp(-.6,.6)
    return out+((bias+mix*shift)[:,:,None]*dirs).sum(1)


class Adaptive(base.Student):
    def __init__(self,k,n):
        self.recipe = CONFIG[k]
        super().__init__(self.recipe[0],n)
        self.adjust = nn.Linear(FEATURES,BASIS)
        nn.init.zeros_(self.adjust.weight)
        nn.init.zeros_(self.adjust.bias)

    def forward(self,y):
        if y.ndim!=2 or y.size(1)!=self.n or y.dtype!=torch.complex64:
            raise ValueError("Wrong native input")
        return render(packet(self,y),self.adjust,self.recipe)


@torch.no_grad()
def fit(model,batches):
    lhs,rhs,count = moments(model,batches)
    return solve(lhs,rhs,count).reshape(BASIS,FEATURES+1),count


@torch.no_grad()
def moments(model,batches,*,observe=None):
    # Use identical joint normal equations for full and restricted feature sets.
    d = FEATURES+1
    device = next(model.parameters()).device
    lhs = torch.zeros(BASIS*d,BASIS*d,dtype=torch.float64,device=device)
    rhs = lhs.new_zeros(BASIS*d)
    count = 0
    for y,teacher in batches:
        out,v,x,g = packet(model,y)
        if observe is not None:
            observe(x)
        scale = rms(out)
        target = (phase_fit(teacher,out)-out)/scale
        corr = ((v/scale[:,None]).conj()*target[:,None]).real.mean(-1)
        f = F.pad(x,(0,1),value=1.)
        # Assemble each block only at feature resolution, never at native IQ length.
        blocks = torch.bmm(f.T.expand(BASIS*BASIS,-1,-1),
                           g.flatten(1).T[:,:,None]*f[None])
        lhs.add_(blocks.view(BASIS,BASIS,d,d).transpose(1,2).reshape_as(lhs).double())
        rhs.add_((corr.T@f).flatten().double())
        count += y.size(0)
    if count==0 or not lhs.isfinite().all() or not rhs.isfinite().all():
        raise ValueError("Invalid BTL1 regression data")
    return lhs,rhs,count


def solve(lhs,rhs,count):
    diag = lhs.diag().clamp_min(count*1.e-8)
    weight = torch.linalg.solve(.5*(lhs+lhs.T)+.005*torch.diag(diag),rhs)
    if not weight.isfinite().all():
        raise ValueError("Invalid gain weights")
    return weight.float().cpu()


@torch.no_grad()
def grouped(models,y):
    first = next(iter(models.values()))
    if any(m.recipe!=CONFIG[k] or m.recipe[0]!=first.recipe[0] for k,m in models.items()):
        raise ValueError("Mismatched source fit")
    parts = packet(first,y)
    return {k:render(parts,m.adjust,m.recipe) for k,m in models.items()}
