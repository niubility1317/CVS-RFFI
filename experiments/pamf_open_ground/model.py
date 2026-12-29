"""An independent PAMF fingerprint projection. All inputs read the same physical record."""
import torch
from torch import nn
from torch.nn import functional as F

WIDTHS = (160,160,160,160,336)
NAMES = ('time','spectrum','pa','reference','sig')
MODES = ('metric','rank','tail','virtual')
FOLDS = {'full':(), 'hold01':(0,1), 'hold23':(2,3), 'hold45':(4,5)}


class Fingerprint(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(sum(WIDTHS),128,bias=False),
                                     nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,64,bias=False))

    def forward(self, x):
        return F.normalize(self.encoder(x),dim=-1)


@torch.no_grad()
def capture(reader, x):
    core, ref, sig = [], [], []
    hooks = [reader.core.id_backbone.register_forward_hook(lambda m,i,o:core.append(o)),
             reader.response_projection.register_forward_hook(lambda m,i,o:ref.append(o)),
             reader.sequence_pool.output_projection.register_forward_pre_hook(lambda m,i:sig.append(i[0]))]
    try:
        z = reader.features(x)
    finally:
        for hook in hooks:
            hook.remove()
    if len(core)!=1 or len(ref)!=1 or len(sig)!=1:
        raise ValueError("Incomplete PAMF forward")
    parts = [core[0][k] for k in ('t_emb','f_emb','pa_local')] + [ref[0],sig[0]]
    if [p.shape for p in parts] != [(len(x),w) for w in WIDTHS]:
        raise ValueError("Wrong PAMF branch shapes")
    return torch.cat([F.normalize(p,dim=1) for p in parts],1),z,reader.classify_features(z)


def objective(net,views,mode,parents):
    if mode not in MODES:
        raise ValueError("Unknown objective")
    if mode == 'virtual':
        # Same two real parents on both RX/day sides. The spherical midpoint at each layer
        # forms one additional episode identity, with five independent records per side.
        a,b = parents
        v = torch.cat([F.normalize(x[:,a]+x[:,b],dim=-1)
                       for x in torch.split(views,WIDTHS,dim=-1)],-1)
        views = torch.cat((views,v[:,None]),1)
    ref,probe = net(views).unbind(0)
    scores = probe @ F.normalize(ref.mean(1),dim=-1).T
    n,k = probe.shape[:2]
    ids = torch.arange(n,device=probe.device)
    metric = F.cross_entropy((12*scores).reshape(-1,n),ids.repeat_interleave(k))
    genuine = scores[ids,:,ids]
    mask = torch.eye(n,device=probe.device,dtype=torch.bool)
    imp = scores.masked_fill(mask[:,None],-torch.inf).amax(2)
    differences = imp[:,None,:,None]-genuine[None,:,None,:]
    values = F.softplus(12*(differences[~mask]+.1)).flatten()
    risk = values.mean()
    if mode == 'tail':
        risk = .5*(risk+values.topk(len(values)//5).values.mean())
    return (metric if mode=='metric' else metric+.5*risk),metric,risk
