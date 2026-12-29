"""An independent PAMF fingerprint projection. All inputs read the same physical record."""
import torch
from torch import nn
from torch.nn import functional as F

WIDTHS = (160,160,160,160,336)
NAMES = ('time','spectrum','pa','reference','sig')
MODES = ('metric','rank','tail','virtual')
BOUNDED = ('tangent', 'tangentv', 'contract', 'contractv')
ANCHORED = ('time', 'timev', 'native', 'nativev') + BOUNDED
FOLDS = {'full':(), 'hold01':(0,1), 'hold23':(2,3), 'hold45':(4,5)}


class Fingerprint(nn.Module):
    def __init__(self,mode="metric"):
        super().__init__()
        self.mode = mode
        if mode.startswith('contract'):
            self.basis = nn.Parameter(torch.randn(160,16)/160**.5)
            return
        width = 160 if mode.startswith('tangent') else 64
        self.encoder = nn.Sequential(nn.Linear(sum(WIDTHS),128,bias=False),
                                     nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,width,bias=False))

    def forward(self, x):
        if self.mode in BOUNDED:
            z = F.normalize(x[..., -160:],dim=-1)
            if self.mode.startswith('contract'):
                q = torch.linalg.qr(self.basis,mode='reduced').Q
                return F.normalize(z-.5*((z @ q) @ q.T),dim=-1)
            v = self.encoder(x[..., :sum(WIDTHS)])
            tangent = v-(v*z).sum(-1,keepdim=True)*z
            return F.normalize(z+.10*tangent/tangent.norm(dim=-1,keepdim=True).clamp_min(1.),dim=-1)
        if self.mode not in ANCHORED:
            return F.normalize(self.encoder(x),dim=-1)
        # Normalized concatenation makes cosine exactly 75% fixed + 25% learned.
        fixed = x[..., :160] if self.mode.startswith('time') else x[..., -160:]
        learned = F.normalize(self.encoder(x[..., :sum(WIDTHS)]),dim=-1)
        return torch.cat((.75**.5*F.normalize(fixed,dim=-1), .5*learned),-1)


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
    if mode not in MODES+ANCHORED:
        raise ValueError("Unknown objective")
    if mode=='virtual' or mode.endswith('v'):
        # Same two real parents on both RX/day sides. The spherical midpoint at each layer
        # forms one additional episode identity, with five independent records per side.
        a,b = parents
        dims = WIDTHS + ((160,) if mode in ANCHORED else ())
        v = torch.cat([F.normalize(x[:,a]+x[:,b],dim=-1)
                       for x in torch.split(views,dims,dim=-1)],-1)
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
