"""Ordered IQ and a learned clean-margin response field, with no reader at inference."""
import torch
from torch import nn
from torch.nn import functional as F
from branch_impact import Impact,Library,features,decision,blend,loss_function as impact_loss
from risk_field import FoldLinear,FOLDS
from iq_inverse import power,delay
from coherent_consensus import phase_tie
from panel import SAMPLE_FIELD_ARMS as ARMS

PATCH=32
WIDTH=80
PAIRS=24
UNITS=25.


def first(key):
    if key not in ARMS:
        raise ValueError("Unknown sample correction")
    return ARMS[ARMS.index(key)//3*3]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+3]


def design(key):
    j=ARMS.index(first(key))//3
    return bool(j&1),bool(j&2)


def rms(z):
    return power(z).mean(-1,True).clamp_min(1.e-9).sqrt()


def detail_input(y,z,p,ordered):
    zero=torch.zeros_like(y[:,:1].real)
    a,q=phase_tie(p,y,zero)
    d,r=phase_tie(p,delay(y,-24),1.-zero)
    scale=rms(p)
    waves=torch.stack((y/rms(y),p/scale,8*(p-z)/scale,(torch.where(r>q,d,a)-p)/scale),1)
    if not ordered:
        waves=waves.reshape(len(y),4,-1,8).mean(-1).repeat_interleave(8,2)
    raw=waves.reshape(len(y),4,-1,PATCH).transpose(1,2)
    return torch.view_as_real(raw).flatten(2)


class Mixer(nn.Module):
    """Mix adjacent patches without a circular boundary. Keep one independent network per fold."""
    def __init__(self,lag):
        super().__init__()
        self.lag=lag
        self.inp=FoldLinear(4*WIDTH,WIDTH)
        self.out=FoldLinear(WIDTH,WIDTH)

    def forward(self,x):
        h=F.layer_norm(x,(WIDTH,))
        k=self.lag
        left=F.pad(h[:,:,:-k],(0,0,k,0))
        right=F.pad(h[:,:,k:],(0,0,0,k))
        update=torch.cat((left,h,right,h.mean(2,True).expand_as(h)),3)
        value=self.out(F.silu(self.inp(update.flatten(1,2))))
        return x+value.reshape_as(x)


def projections(rows,delta):
    # Eight contiguous time windows, real inner products in the complex IQ space.
    folds,n,length=rows.shape
    q=delta.size(1)
    a=torch.view_as_real(rows.reshape(folds,n,8,-1)).flatten(3).permute(1,2,0,3)
    b=torch.view_as_real(delta.reshape(n,q,8,-1)).flatten(3).permute(0,2,3,1)
    return (a@b).permute(2,0,3,1)/(length//8)


class Field(nn.Module):
    def __init__(self,key):
        super().__init__()
        self.ordered,_=design(key)
        self.static=Impact()
        self.stem=FoldLinear(8*PATCH,WIDTH)
        self.blocks=nn.Sequential(Mixer(1),Mixer(2),Mixer(4))
        self.decode=FoldLinear(WIDTH,4*PATCH)
        self.rank=nn.Sequential(FoldLinear(24,48),nn.SiLU(),FoldLinear(48,1))
        nn.init.zeros_(self.decode.weight)
        nn.init.zeros_(self.decode.bias)

    def forward(self,y,z,candidates,x):
        p=candidates[:,-1]
        score,branch,fraction=self.static(x)
        raw=detail_input(y,z,p,self.ordered)
        h=self.stem(raw.flatten(0,1)[None].expand(FOLDS,-1,-1))
        h=self.blocks(h.reshape(FOLDS,len(y),-1,WIDTH))
        decoded=self.decode(F.layer_norm(h,(WIDTH,)).flatten(1,2))
        waves=decoded.reshape(FOLDS,len(y),-1,2,PATCH,2).transpose(2,3)
        noise,field=torch.view_as_complex(waves.contiguous()).flatten(3).unbind(2)
        delta=(candidates-z[:,None])/rms(p)[:,None]
        if not self.ordered:
            delta=delta.reshape(len(y),12,-1,8).mean(-1).repeat_interleave(8,2)
        unit=delta/(rms(delta)+.005)
        evidence=torch.cat((projections(noise,unit),projections(field,unit),
                            projections(field,delta)),3)
        rank=self.rank(evidence.flatten(1,2)).reshape_as(score)
        correction=(rank-self.rank(torch.zeros_like(evidence[:,:,:1]).flatten(1,2)).reshape(FOLDS,len(y),1))
        return (score+correction)*x[None,:,:,0,-1],branch,fraction,noise,field


def objective(key,output,gain,branch,fraction,rx,n_target,d_target):
    _,paired=design(key)
    score,_,_,noise,field=output
    base=impact_loss("BIP9",output[:3],gain,branch,fraction,rx)
    mask=(rx[None]!=torch.arange(FOLDS,device=rx.device)[:,None]).float()
    n_error=power(noise-n_target[None]).mean(2)
    d_error=power(field-d_target[None]).mean(2)
    dense=.05*n_error+.08*d_error/(.01+power(d_target).mean(1)[None])
    loss=base+((dense*mask).sum(1)/mask.sum(1).clamp_min(1)).sum()
    if paired:
        a,b=slice(0,PAIRS),slice(PAIRS,2*PAIRS)
        use=mask[:,a]*mask[:,b]
        err=score-gain[None]
        pair=(err[:,a]-err[:,b]).square().mean(2)
        nd=noise-n_target[None]
        gd=field-d_target[None]
        noise_diff=power(nd[:,a]-nd[:,b]).mean(2)
        target_power=power(d_target[a]-d_target[b]).mean(1)
        repair_diff=power(gd[:,a]-gd[:,b]).mean(2)/(.02+target_power[None])
        pair=pair+.04*noise_diff+.04*repair_diff
        loss=loss+((use*pair).sum(1)/use.sum(1).clamp_min(1)).sum()
    return loss


def restore(key,z,candidates,out):
    mode=ARMS.index(key)%3
    if mode==2:
        p=candidates[:,-1]
        return p+rms(p)*out[-1].mean(0)/UNITS,None
    w=decision("BIP0" if mode==0 else "BIP2",out[0])
    return blend(z,candidates,w),w


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        self.key=key
        self.base=Library(n)
        self.head=Field(key)

    def source_omissions(self):
        return ["raw","full","anchor","prior"]

    def forward(self,y,*,omit=""):
        if omit=="anchor":
            return self.base.unit.spectral.base(y)
        z,candidates=self.base(y)
        if omit=="prior":
            return candidates[:,-1]
        out=self.head(y,z,candidates,features(y,z,candidates))
        return restore(self.key,z,candidates,out)[0]
