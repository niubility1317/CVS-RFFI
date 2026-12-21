"""Match teacher waveform and the two largest local logit contrasts without a deployed reader."""
import torch
from torch.nn import functional as F

import bindings as b
from twc_periodic import PeriodicStudent,groups
from sfx5_mobile import rms,phase_fit
from panel import TWC_JACOBIAN_ARMS as KEYS


# Name the architecture only. There is no PWC weight loading.
CONFIG = dict(zip(KEYS,(
    (shape,views,strength)
    for shape in ("PWC0","PWC6","PWC3")
    for views,strength in ((6,0.),(18,0.),(18,.025),(18,.12))
),strict=True))
NAMES = ("total","final","base","anchor","edit","features","contrast","first","gradient")


def student(key,base=None):
    return PeriodicStudent(CONFIG[key][0],base)


def complement(scene,shard):
    # Remove precisely the original six positions from each row. The remaining
    # twelve include five additional low-urban channels and three low-suburban.
    if scene.shape!=(150,18):
        raise ValueError("Wrong source block")
    taken = torch.zeros_like(scene,dtype=torch.bool)
    rows = torch.arange(150)
    for i,n in enumerate((2,2,4,2,2,6)):
        hit = scene==i
        if not (hit.sum(1)==n).all():
            raise ValueError("Incomplete channel bank")
        ordered = hit.nonzero()[:,1].reshape(150,n)
        taken[rows,ordered[rows,(rows+shard)%n]] = True
    return (~taken).flatten().nonzero().flatten().reshape(150,12)


@torch.no_grad()
def sensitivity(reader,transform,side,wave):
    # Both contrasts are defined by the frozen teacher prediction alone.
    with torch.enable_grad():
        y = wave.detach().requires_grad_()
        score,_ = b.forward(reader,transform(y),side)
        vals = score.topk(3,dim=1).values
        result = []
        for j in (1,2):
            delta = vals[:,0]-vals[:,j]
            g, = torch.autograd.grad(delta.sum(),y,retain_graph=j==1)
            result.append(g/g.norm(dim=1,keepdim=True).clamp_min(1.e-7))
    return torch.stack(result,1).detach(),(vals[:,:1]-vals[:,1:]).detach()


def objective(net,key,aux,data,progress):
    out,obs,z,edits,h = net.details(data["y"],data["initial"],data["logit"])
    scale = rms(data["final"])
    def mse(x,target):
        return ((x-phase_fit(target,x))/scale).abs().square().mean(1)
    wave = mse(out,data["final"])
    final = wave.mean()+.3*wave[-4:].mean()
    base = mse(obs,data["observation"]).mean()
    anchor = mse(z,data["z"]).mean()
    phase = (z.detach()*data["z"].conj()).mean(1,True)
    ref = data["edits"]*(phase/phase.abs().clamp_min(1.e-8))[:,None]
    edit = ((edits-ref).abs().square().mean((1,2))/
            (ref.abs().square().mean((1,2))+(.008*scale.flatten()).square())).mean()
    feature = F.smooth_l1_loss(aux(h.reshape(len(h),16,-1,64).mean(2)),data["features"])
    # Project the phase-aligned student error into teacher logit directions.
    align = (data["final"]*out.detach().conj()).mean(1,True)
    error = (out*(align/align.abs().clamp_min(1.e-8))-data["final"])/scale
    shift = (error[:,None]*data["g"].conj()).real.sum(2)
    cost = F.smooth_l1_loss(shift,torch.zeros_like(shift),reduction="none",beta=.1)
    weight = (.25+torch.exp(-data["gap"].clamp(0.,16.)/2.))
    contrast = (weight*cost).mean()/weight.mean()
    # Bound intentional edits by supervising the actual teacher displacement.
    wanted = data["final"]-data["observation"]
    first = (((out-obs-wanted)/scale).abs().square().mean(1)/
             ((wanted/scale).abs().square().mean(1)+.012)).mean()
    total = (final+.35*base+.4*anchor+.008*edit+.035*feature+.006*first
             +min(1.,progress/.25)*CONFIG[key][2]*contrast)
    return total,torch.stack((total,final,base,anchor,edit,feature,contrast,first)).detach()
