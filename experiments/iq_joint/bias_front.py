"""Penalize the retained error shared by independent noise realizations."""
from functools import partial
import json
import torch
import paired_front as base
from paired_front import rms, PARENT, grouped
from panel import BIAS_FRONT_ARMS as KEYS

CONFIG = dict(zip(KEYS,(.5,1.),strict=True))
FIELDS = (*base.FIELDS[:-1],"conditional_bias",base.FIELDS[-1])
objective = partial(base.objective,bias_weight=.9)
DRAWS = 8


def group_keys(g):
    if g!=0:
        raise ValueError("Only one bias-corrected fit")
    return KEYS


class Recovery(base.Recovery):
    def __init__(self,key,backbone,n):
        super().__init__(base.KEYS[KEYS.index(key)],backbone,n)
        self.key = key


def previous(root,side,n):
    # Used only in the post-freeze source comparison.
    d = root/side/"PNF1"
    m = json.loads((d/"frozen.json").read_text())
    if (m["side"]!=side or m["key"]!="PNF1" or m["parent_key"]!=PARENT or
            m["steps"]!=7200 or m["noise_pairs"]!=172800 or m["seed"]!=2026122402
            or m["target_reads"] or m["U_label_reads"] or m["f_updated"]
            or m["recipe"]!=[1.] or m["file_bytes"]!=(d/"final.pt").stat().st_size):
        raise ValueError("Wrong reference denoiser")
    weights = torch.load(d/"final.pt",map_location="cpu",weights_only=True)
    out = base.Cleaner(n)
    out.load_state_dict({k.removeprefix("cleaner."):v for k,v in weights.items()
                         if k.startswith("cleaner.")},strict=True)
    return out.eval().requires_grad_(False)


def decompose(errors):
    # errors: [draw, packet, sample] in the noisy receiver's coordinates.
    avg = errors.mean(0)
    var = (errors-avg).abs().square().mean((0,2))*len(errors)/(len(errors)-1)
    bias = avg.abs().square().mean(1)-var/len(errors)
    return avg,bias,var


@torch.no_grad()
def diagnose(net,control,y,s,label,generator,read):
    level = rms(y-s)
    noises = [level*torch.randn(s.shape,device=s.device,dtype=s.dtype,generator=generator)
              for _ in range(DRAWS)]
    columns = []
    for cleaner in (control,net.cleaner):
        errors = torch.stack([noise-cleaner(s+noise)[0] for noise in noises])
        avg,bias,var = decompose(errors)
        scale = rms(s).flatten().square()
        # The two diagnostics are source counterfactuals, never deployment signals.
        centered = (errors[0]-errors[1])/(2.**.5)
        hits = [(read(net.backbone(t))==label).float() for t in (s+avg,s+centered)]
        columns.extend((bias/scale,var/scale,*hits))
    return torch.stack(columns,1)


def summary(result):
    if result.shape!=(300,8) or not torch.isfinite(result).all():
        raise ValueError("Incomplete bias/variance diagnostic")
    return {name:dict(draws=DRAWS,bias_power=float(result[:,i].mean()),
                      variance=float(result[:,i+1].mean()),mean_error_agree=int(result[:,i+2].sum()),
                      centered_agree=int(result[:,i+3].sum())) for name,i in (("PNF1",0),("BVC1",4))}
