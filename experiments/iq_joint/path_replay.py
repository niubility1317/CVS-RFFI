"""Time-varying inverse and local fingerprint correction from one IQ observation."""
import torch
from torch import nn
from torch.nn import functional as F
from iq_inverse import power,action,adjoint,delay,LAGS
from twin_residual import Context,tokens,signal,WIDTH,PATCH,TWINS
from temporal_critic import CriticInverse
from fingerprint_preserve import physical
from path_replay_data import replay,undo_alignment
from panel import PATH_REPLAY_ARMS as ARMS


def design(key):
    if key not in ARMS:
        raise ValueError("Unknown path experiment")
    return ARMS.index(key)


def rms(z):
    return power(z).mean(1,True).clamp_min(1.e-7).sqrt()


def lift(v,n):
    return F.interpolate(v.transpose(1,2),size=n,mode="linear",align_corners=False)


def local_energy(z):
    return power(z.reshape(len(z),-1,PATCH)).mean(2)


def fusion(a,d,g):
    # Bound opposing local updates while retaining the component orthogonal to physics.
    av=a.reshape(len(a),-1,PATCH)
    dv=d.reshape_as(av)
    proj=(dv*av.conj()).real.mean(2)/(power(av).mean(2)+1.e-5)
    conflict=proj.clamp(-1.,0.).unsqueeze(-1)
    safe=(dv-.75*conflict*av).flatten(1)
    return g[:,0]*a+g[:,1]*safe


class PathEditor(nn.Module):
    def __init__(self,key):
        super().__init__()
        self.idx=design(key)
        self.stem=nn.Sequential(nn.Linear(6*PATCH,WIDTH),*[Context(d) for d in (1,2,4,8)],
                                nn.LayerNorm(WIDTH))
        self.noise=nn.Linear(WIDTH,2*PATCH+1)
        self.channel=nn.Linear(WIDTH,14)
        self.combine=nn.Sequential(nn.Linear(WIDTH+4*PATCH+15,WIDTH),nn.SiLU(),
                                   Context(1),Context(2),nn.LayerNorm(WIDTH))
        self.edit=nn.Linear(WIDTH,2*PATCH+2+10)
        self.gate=nn.Linear(WIDTH,2)
        nn.init.zeros_(self.edit.weight)
        nn.init.zeros_(self.edit.bias)
        nn.init.zeros_(self.channel.weight)
        nn.init.zeros_(self.channel.bias)

    def forward(self,y,base):
        n=y.size(1)
        scale=rms(base)
        u,x=y/rms(y),base/scale
        f=self.stem(tokens(torch.stack((u,x,delay(u,-24)),1)))
        noise=self.noise(f)
        noise_iq=signal(noise[:,:,:-1])
        taps=self.channel(f)
        w=lift(taps,n)
        # Complex correlation identifies the two acquisition coordinates without a side flag.
        lags=torch.stack([delay(x,k) for k in LAGS],1)
        corr=(u[:,None]*lags.conj()).mean(2,True)
        prior=corr*(8*power(corr)).softmax(1)
        h=prior+.32*torch.complex(w[:,:6].tanh(),w[:,6:12].tanh())
        image=.15*torch.complex(w[:,12].tanh(),w[:,13].tanh())
        observed=u-noise_iq
        z=x
        for _ in range(2):
            error=observed-action(z,h,image)
            step=adjoint(error,h,image)
            z=z+.4*step/(.25+power(h).sum(1))
        correction=z-x
        feature=self.combine(torch.cat((f,noise,taps,tokens(correction[:,None])),2))
        edits=self.edit(feature)
        gain=lift(edits[:,:,:2],n)
        update=.4*torch.complex(gain[:,0].tanh(),gain[:,1].tanh())*correction
        detail=.12*signal(edits[:,:,2:2+2*PATCH].tanh())
        coeff=lift(edits[:,:,2+2*PATCH:],n).tanh()
        left,right=delay(x,1),delay(x,-1)
        basis=torch.stack((x,x.conj(),.5*(right-left),.25*(right+left-2*x),correction),1)
        limited=.08*(basis*torch.complex(coeff[:,:5],coeff[:,5:])).sum(1)
        if self.idx==8:
            delta=limited
        elif self.idx==9:
            delta=detail
        elif self.idx==10:
            delta=update
        elif self.idx==11:
            delta=update+detail
        else:
            delta=fusion(update,detail,2*lift(self.gate(feature),n).sigmoid())
        return base+scale*delta,noise_iq,noise[:,:,-1],h,image,scale*update,scale*detail


class Recovery(nn.Module):
    def __init__(self,key,n,parent=None):
        super().__init__()
        self.parent=CriticInverse("TC1",n) if parent is None else parent
        self.parent.eval().requires_grad_(False)
        self.editor=PathEditor(key)

    def source_omissions(self):
        return ["raw","full","anchor","physics","detail","sum"]

    def forward(self,y,*,omit=""):
        base=self.parent(y)
        if omit=="anchor":
            return base
        z,_,_,_,_,p,d=self.editor(y,base)
        if omit=="physics":
            return base+p
        if omit=="detail":
            return base+d
        if omit=="sum":
            return base+p+d
        return z


def objectives(idx,side,outputs,y,base,target,truth):
    z,noise,logvar,h,image,_,_=outputs
    s,x,hp,state,fir,clean=truth
    scale=rms(y)
    true_noise=(y-s)/scale
    true_signal=s/scale
    noise_err=power(noise-true_noise).mean()
    var=(local_energy(true_noise)+1.e-5).log()
    confidence=F.smooth_l1_loss(logvar,var)
    t=target/rms(base)
    estimate=action(t,h,image)
    estimated=power(estimate-true_signal).mean()
    actual=z.new_zeros((),dtype=torch.float32)
    code=idx if idx<8 else 7
    if code&2 and idx!=16:
        # Compare in the simulator receive frame. Undo the clean coordinate
        # correction before applying the exact real-linear operator.
        inv=undo_alignment(side,s,x)
        both=torch.cat(((z-target)*inv,(base-target)*inv))
        err,ref=replay(both,side,fir,hp.repeat(2,1,1),state.repeat(2,1)).chunk(2)
        err=torch.where(clean,z-target,err)
        ref=torch.where(clean,base-target,ref)
        num=power(err).mean(1)-power(ref).mean(1)
        actual=(num/(power(ref).mean(1)+.01*power(s).mean(1).clamp_min(1.e-7))).mean()
    twins=TWINS if len(y)>=2*TWINS else 1
    left,right=slice(0,twins),slice(twins,2*twins)
    # Both observations share the same receive gain but have different measured RMS.
    residual=noise*scale
    gap=(residual[left]-residual[right])-(y[left]-y[right])
    stable=power((estimate[left]*scale[left]-estimate[right]*scale[right])/rms(s[left])).mean()
    pair=power(gap/rms(s[left])).mean()+stable
    phys=physical(z,base,target)
    out=phys
    if code&1:
        out=out+.12*noise_err+.003*confidence
    if code&2:
        if idx!=16:
            out=out+.15*actual
        if idx!=17:
            out=out+.12*estimated
    if code&4:
        out=out+.06*pair
    return out,torch.stack((phys,noise_err,confidence,estimated,actual,pair)).detach()
