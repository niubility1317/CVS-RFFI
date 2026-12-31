"""Relative identity and waveform risk for a new independent replay cycle."""
import torch
from torch.nn import functional as F
from carrier import reference_rotation
from inherited import rms


def fraction(target,base,candidate):
    # Scalar projection onto a single packet's candidate direction, training supervision only.
    direction=candidate-base
    num=((target-base)*direction.conj()).real.sum(-1)
    den=direction.abs().square().sum(-1)
    return (num/den.clamp_min(1.e-7)).clamp(0,1)


def objective(model,parts,x,tx,extra,which,guide):
    z=parts[-1]
    delta,quality=model(parts)
    pred=z+delta
    n=len(x)
    with torch.no_grad():
        raw=x/rms(x)
        gold=raw.repeat_interleave(4,0)
        base=z/rms(z)
        ramp=reference_rotation(z,gold)
        phase=((gold*(base*ramp).conj()).mean(1,True)).angle()
        align=ramp*torch.polar(torch.ones_like(phase),phase)
        b_wave=base*align
        old=(b_wave-gold).abs().square().mean(-1)
        clean_logits,h=guide(x)
        clean_h=F.normalize(h.flatten(1),dim=1).repeat_interleave(4,0)
        _,h0=guide(z)
        base_h=F.normalize(h0.flatten(1),dim=1)
        teacher=clean_logits.repeat_interleave(4,0)
        l=tx>=0
        valid=tx[l]
    aligned=pred/rms(pred)*align
    diff=(aligned-gold).abs().square().mean(-1)
    ratio=(diff/(old+.003)).view(n,4)
    wave=ratio[:,1:].mean()+.75*ratio[:,0].mean()
    i=torch.arange(n,device=z.device)
    replay=aligned.view(n,4,-1)
    twin=(replay[i,1+which.clamp_min(0)]-replay[:,3]).abs().square().mean(-1)
    twin=2.*(twin*(extra==0)).mean()
    logits,feat=guide(pred)
    output_h=F.normalize(feat.flatten(1),dim=1)
    dist=1.-(clean_h*output_h).sum(-1)
    prior=1.-(clean_h*base_h).sum(-1)
    identity=dist.mean()+1.5*F.relu(dist-prior).mean()
    # U contributes no true class. Its only anchors are its own clean features and distribution.
    soft=4.*F.kl_div((logits/2).log_softmax(1),(teacher/2).softmax(1),reduction="batchmean")
    ce=F.cross_entropy(logits.view(n,4,-1)[l].flatten(0,1),
                       valid.repeat_interleave(4),reduction="sum")
    supervised=10.*ce/(4*n)
    with torch.no_grad():
        wh=fraction(gold,b_wave,aligned)
        fh=fraction(clean_h,base_h,output_h)
        target=.25*wh+.75*fh
        parent_cost=prior+.15*old
        out_cost=dist+.15*diff
        beneficial=(out_cost<parent_cost).float()
    scale,benefit=quality.unbind(1)
    risk=F.binary_cross_entropy_with_logits(scale,target)+F.binary_cross_entropy_with_logits(benefit,beneficial)
    power=(rms(delta)/rms(z)).square().mean()
    loss=.10*wave+.20*twin+.55*identity+.035*soft+.018*supervised+.06*risk+.4*power
    return loss,torch.stack((loss,wave,twin,identity,soft,supervised,risk,power)).detach()
