"""Source-only two-reader gradients in complex output space, with one unused reader for diagnostics."""
from functools import partial
import torch
from torch.nn import functional as F
from crossview_cycle import Recovery as Basic
import cycle_field as base
from ramp_field import match, PARENT, align, parts, rms
from peer_cycle import grouped, cmx
from panel import DUAL_GUIDE_ARMS as KEYS

CONFIG = dict(zip(KEYS,((False,False),(True,False),(False,True),(True,True)),strict=True))
FIELDS = ("loss","wave","twin","clean","shape","step_rms","identity_first","identity_second",
          "negative_inner","first_weight","combined_rms","grad")


def group_keys(g):
    if g not in (0,1):
        raise ValueError("Unknown two-reader fit")
    return KEYS[g+2],KEYS[g]


class Recovery(Basic):
    recipes = CONFIG


def mix(a,b,adaptive):
    # Minimize ||b + w (a-b)||^2 on [0,1] per packet in the real IQ inner product.
    diff = a-b
    denom = diff.abs().square().sum(1,True)
    w = torch.full_like(denom,.5)
    if adaptive:
        opt = -(b*diff.conj()).real.sum(1,True)/denom.clamp_min(1.e-24)
        w = torch.where(denom>1.e-24,opt.clamp(0.,1.),w)
    return b+w*diff,w


def guide_term(y,z,clean,reader,cached):
    with torch.no_grad():
        scores0,h0 = reader(clean)
        if cached is None:
            base_scores = reader(z)[0]
        else:
            scores0,base_scores = cached
        conf,label = scores0.softmax(1).max(1)
        trust = conf.square()
        other = F.one_hot(label,num_classes=scores0.size(1)).bool()
    def margin(t):
        return t.gather(1,label[:,None]).flatten()-t.masked_fill(other,-torch.inf).amax(1)
    sample = y.detach().requires_grad_(True)
    scores,h = reader(sample)
    soft = (trust*F.kl_div((scores/2).log_softmax(1),(scores0/2).softmax(1),
                          reduction="none").sum(1)*4).mean()
    protect = (trust*F.softplus(margin(base_scores).clamp(.75,2.)-margin(scores))).mean()
    feature = (1-F.cosine_similarity(h.flatten(1),h0.flatten(1),dim=1)).mean()
    val = .035*soft+.060*protect+.12*feature
    grad = torch.autograd.grad(val,sample)[0]
    return val.detach(),grad.detach()


def guided(y,z,clean,clean_scores,anchor_scores,*,readers,adaptive):
    va,a = guide_term(y,z,clean,readers[0],(clean_scores,anchor_scores))
    vb,b = guide_term(y,z,clean,readers[1],None)
    direction,w = mix(a,b,adaptive)
    # Keep the logged scalar on the same scale as the two RPA guide losses.
    surrogate = ((y-y.detach())*direction.conj()).real.sum()
    conflict = ((a*b.conj()).real.sum(1)<0).float().mean()
    stats = torch.stack((va,vb,conflict,w.mean(),rms(direction).mean()))
    return surrogate+.5*(va+vb),stats


def objective(net,data,clean,clean_scores,anchor_scores,readers,progress):
    if len(readers)!=2:
        raise ValueError("Only two guide readers permitted")
    term = partial(guided,readers=readers,adaptive=CONFIG[net.key][0])
    return base.objective(net,data,clean,clean_scores,anchor_scores,None,progress,carrier_fit=match,dual=term)
