"""Source-supervised local calibration of the TC1 anchor and paired edit estimates."""
import torch
from torch import nn
from torch.nn import functional as F

import twc_frequency as previous
from iq_inverse import delay,gradient
from panel import LOCAL_PROJECTION_ARMS as KEYS
from sfx5_mobile import rms,phase_fit


CONFIG = dict(zip(KEYS,(
    (kind,loss)
    for kind in ("single","separate","span","smooth")
    for loss in ("signal","project","response")
),strict=True))
NAMES = previous.prior.modes.mp.NAMES[:-1]+("projection","regret","adjustment","gradient")


@torch.no_grad()
def projection(d,desired,real=False):
    """Teacher-only, regularized and independent within each physical sample window."""
    width = d.size(-2)
    gram = d.mH@d/width
    ridge = .01*gram.diagonal(dim1=-2,dim2=-1).real+1.e-5
    y = desired.reshape(*d.shape[:-1],1)
    rhs = d.mH@y/width
    if real:
        gram,rhs = gram.real,rhs.real
    # Flatten the tiny systems to use a single batched solve.
    n = d.size(-1)
    matrix = gram+torch.diag_embed(ridge)
    coef = torch.linalg.solve(matrix.reshape(-1,n,n),rhs.reshape(-1,n,1))
    return (d@coef.to(d).reshape_as(rhs)).reshape_as(desired)


class ProjectionStudent(previous.FrequencyStudent):
    def __init__(self,key,n,source=None):
        # Construct the frequency architecture from the TWC3 prior, never a FRQ checkpoint.
        super().__init__("FRQ9",n,source)
        self.adjust = CONFIG[key][0]
        output = {"single":1,"separate":6,"span":14,"smooth":14}[self.adjust]
        with torch.random.fork_rng(devices=[]):
            self.local_map = nn.Sequential(nn.Linear(99,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU())
            self.local_out = nn.Linear(48,output)
            nn.init.zeros_(self.local_out.weight)
            nn.init.zeros_(self.local_out.bias)

    def refine(self,y,initial,logit):
        out,obs,z,edits,h = super().details(y,initial,logit)
        batch,n = y.shape
        width = n if self.adjust=="single" else 32
        frames = n//width
        scale = rms(obs).detach()
        # Use detached proposals so the backbone cannot amplify a calibration target.
        with torch.no_grad():
            x = out/scale
            raw = y/rms(y)
            a = logit.softmax(1)[:,1:]
            aligned = raw+a*(delay(raw,-24)-raw)
            valid = 1-a*(torch.arange(n,device=y.device)>=n-24).float()
            mismatch = valid*(aligned-x)
            vectors = torch.stack(((z-obs)/scale,edits[:,0]/scale,edits[:,1]/scale,
                                   (obs-initial)/scale,mismatch,gradient(x),x),-1)
            vectors = vectors.reshape(batch,frames,width,7)
            power = vectors.abs().square().mean(2)
            unit = vectors/(power[:,:,None]+1.e-5).sqrt()
            reference = torch.stack((x,mismatch),2).reshape(batch,frames,width,2)
            cross = torch.view_as_real(unit.mH@reference/width).flatten(2)
            local = h.detach().reshape(batch,frames,width//4,64).mean(2)
            features = torch.cat((local,(power+1.e-6).log()/6,cross),-1)
            if self.adjust=="single":
                directions = vectors[:,:,:,:3].sum(-1,True)
            elif self.adjust=="separate":
                directions = vectors[:,:,:,:3]
            else:
                directions = vectors
        coeff = self.local_out(self.local_map(features)).tanh()
        if self.adjust=="single":
            delta = .9*coeff*directions[...,0]
        else:
            bound = coeff.new_tensor([.9,.9,.9,.4,.18,.12,.06])[:directions.size(-1)]
            if self.adjust=="smooth":
                coeff = F.interpolate(coeff.transpose(1,2),size=n,mode="linear",
                                      align_corners=False).transpose(1,2)
                coeff = coeff.reshape(batch,frames,width,-1)
            else:
                coeff = coeff[:,:,None]
            gain = torch.complex(coeff[...,::2],coeff[...,1::2])*bound
            delta = (directions*gain).sum(-1)
        delta = delta.reshape(batch,n)*scale
        return (out+delta,obs,z,edits,h),out,directions,delta

    def details(self,y,initial,logit):
        return self.refine(y,initial,logit)[0]


def groups(net):
    early,late = previous.groups(net)
    new = nn.ModuleList([net.local_map,net.local_out]).requires_grad_(True)
    return early,late+list(new.parameters())


def objective(net,key,aux,data,reader,transform,side,progress):
    parts,base,d,delta = net.refine(data["y"],data["initial"],data["logit"])
    kind,style = CONFIG[key]
    loss,log = previous.prior.modes.mp.previous.objective(
        net,"PWC0",aux,data,reader,transform,side,progress,details=parts,
        clean_count=len(base)//13,signal_kd=.032 if style=="response" else .012)
    scale = rms(parts[1]).detach()
    ref = (phase_fit(data["final"],base)-base.detach())/scale
    move = delta/scale
    regret = F.relu(((ref-move).abs().square()-ref.abs().square())
                    .reshape(len(base),-1,d.size(-2)).mean(-1)).mean()
    fit = move.real.new_zeros(())
    if style!="signal":
        best = projection(d,ref,kind=="single")
        fit = (move-best).abs().square().mean()
        loss = loss+min(1.,progress/.35)*(.5*fit+.25*regret)
    return loss,torch.cat((loss.detach().view(1),log[1:],fit.detach().view(1),
                            regret.detach().view(1),move.detach().abs().square().mean().view(1)))


def accumulate(net,key,aux,data,reader,transform,side,progress):
    return previous.prior.accumulate(net,key,aux,data,reader,transform,side,progress,
                                     objective_fn=objective)
