"""Parallel second-stage transfer with both physical TC1 paths intact."""
import torch
from torch import nn

from btf23_transfer import PARENT, pairs
from panel import BTF_FACTOR_ARMS as KEYS
from rca5_field_bridge import FieldBridge
from sfx5_asym import prune

# Retain both response paths. Sweep axial widths, rank in each wave prior,
# and optional low rank context analysis/synthesis. Each row reuses source moments.
PLANS = (
    (192,112,96,0),
    (144,96,64,0),
    (96,64,48,0),
    (64,48,32,0),
    (192,112,96,112),
    (144,96,64,80),
    (96,64,48,48),
    (64,48,32,32),
)
CONFIG = dict(zip(KEYS,(
    (*plan,w,m)
    for plan in PLANS
    for w,m in ((64,96),(48,64),(32,48))
),strict=True))


def group_keys(group):
    if group not in range(8):
        raise ValueError("Wrong factor group")
    return KEYS[group*3:group*3+3]


@torch.no_grad()
def factor(op,rank,fit):
    # For a transposed convolution, U acts on input channels before
    # the temporal synthesis. Ordinary convolutions mix channels last.
    transposed = isinstance(op,nn.ConvTranspose1d)
    if op.groups!=1 or op.bias is None:
        raise ValueError("Only full biased convolutions may be split")
    if transposed:
        left = nn.Conv1d(op.in_channels,rank,1,bias=False)
        right = nn.ConvTranspose1d(rank,op.out_channels,op.kernel_size,op.stride,op.padding,
                                   op.output_padding,dilation=op.dilation)
    else:
        left = nn.Conv1d(op.in_channels,rank,op.kernel_size,op.stride,op.padding,op.dilation,bias=False)
        right = nn.Conv1d(rank,op.out_channels,1)
    if fit:
        u,s,v = torch.linalg.svd(op.weight.flatten(1).double(),full_matrices=False)
        basis = (u[:,:rank]*s[:rank]).float()
        reduced = v[:rank].float()
        if transposed:
            left.weight.copy_(basis.T[:,:,None])
            right.weight.copy_(reduced.reshape_as(right.weight))
        else:
            left.weight.copy_(reduced.reshape_as(left.weight))
            right.weight.copy_(basis[:,:,None])
        right.bias.copy_(op.bias)
    return nn.Sequential(left,right)


class Factor(FieldBridge):
    @torch.no_grad()
    def __init__(self,key,n,weights=None,fit=None):
        super().__init__(PARENT,n)
        self.plan = CONFIG[key]
        mlp,local,wave,context,stem,mix = self.plan
        if (weights is None)!=(fit is None):
            raise ValueError("Missing frozen BTF23 or source calibration")
        if weights is not None:
            self.load_state_dict(weights,strict=True)
        moments = None if fit is None else fit["moments"]
        prune(self,None,moments,pairs=list(pairs(self)),widths={0:mlp,8:local,2:stem,3:mix})
        for module in self.prior.wave.priors:
            deep = module.deep
            for i in (0,-1):
                deep[i] = factor(deep[i],wave,fit is not None)
            if wave<96:
                for block in deep[1:-1]:
                    block.op[5] = factor(block.op[5],wave,fit is not None)
        if context:
            kernel = self.prior.base.context.kernel
            kernel.slow[0] = factor(kernel.slow[0],context,fit is not None)
            kernel.up = factor(kernel.up,context,fit is not None)
        self.eval().requires_grad_(False)


@torch.no_grad()
def grouped(models,y):
    import lcd6_shared as shared
    first = next(iter(models.values()))
    if any(net.plan!=CONFIG[k] or net.plan[:4]!=first.plan[:4] for k,net in models.items()):
        raise ValueError("Different TC1 operators")
    a,t,w,logits,state = first.prior.represent(y,details=True)
    z = shared.anchor(first.value,first.prior.coef,y,a,t,w,logits,state)
    p = shared.orientation(y,z)[0]
    output = {}
    for k,net in models.items():
        h = net.edit.encode(y,a,t[:,0],logits,state)
        changes,_ = net.edit.edit(h,y,a,z)
        fused = z+(1.-p)*changes[:,0]+p*changes[:,1]
        data = dict(edited=fused,base=a,cp=t[:,0],logits=logits)
        output[k] = net.finish(y,data)[0]
    return output
