"""A large residual teacher in the native PGT2 modal frame. Only same-packet IQ enters."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from common import BASE,BATCHES,CYCLE,CARRIER,MODAL_ARMS,MODAL,N,RUN,SIDE,check,read
from inherited import foundation,PARENTS,rms

ARMS=MODAL_ARMS
ACTIONS=("PGT2","raw","TC1","unit",*ARMS)
A=len(ACTIONS)
ROOT=BASE/SIDE
WIDTH=1536
RANK=64
DIM=5*2*RANK+75


def unit_phase(x):
    return torch.polar(torch.ones_like(x.real),x.angle())


def real_pair(x):
    return torch.view_as_real(x.resolve_conj()).flatten(1)


class Frame:
    def __init__(self,api,parent):
        self.api,self.parent=api,parent
        self.basis=parent.core.frame
        self.sigma=(self.basis.energy+.002).sqrt()
        self.scale=self.sigma.clamp(max=.025*math.sqrt(N[SIDE]))

    @torch.no_grad()
    def encode(self,y):
        packet=self.api.gain.packet(self.parent,y)
        out,v,q,_=packet
        pg=self.api.render(packet,self.parent.adjust,self.parent.recipe)
        tc=out-v[:,2]-v[:,3]
        obs=tc-v[:,1]
        initial=obs-v[:,0]
        rot=self.parent.core.coordinates(initial)
        if rot is None:
            rot=torch.ones_like(pg[:,:1])
        norm=rms(pg)
        coeff=self.basis.analysis(torch.stack((pg,obs,tc,out,initial),1)/norm[:,None]*rot[:,None].conj())
        phase=unit_phase(coeff[:,0,:1])
        std=coeff*phase[:,None].conj()/self.sigma
        feats=torch.cat((real_pair(std[:,:1]),real_pair(std[:,1:]-std[:,:1]),q),1).clamp(-8.,8.)
        if CARRIER:
            # Preserve the phase also when clipping an unusually large mode.
            a=std[:,0]
            feats[:,:128]=real_pair(a*(8/a.abs().clamp_min(8)))
        return feats,(pg,rot*phase,norm,tc,out)

    def target(self,ctx,clean):
        pg,rot,norm,_,_=ctx
        ref=clean/rms(clean)
        ref=ref*unit_phase((pg*ref.conj()).mean(1,keepdim=True))
        c=self.basis.analysis((ref-pg/norm)*rot.conj())/self.scale
        return real_pair(c).clamp(-3.,3.)

    def response(self,ctx,gradient):
        _,rot,norm,_,_=ctx
        g=self.basis.analysis(gradient*rot.conj()*norm)*self.scale
        weight=g.abs()
        w=(weight/weight.mean(1,keepdim=True).clamp_min(1.e-9)).clamp_max(6.).repeat_interleave(2,1)
        if CARRIER:
            return torch.cat((w,F.normalize(real_pair(g),dim=1,eps=1.e-9)),1)
        return w

    def render(self,ctx,pred):
        pg,rot,norm,_,_=ctx
        coeff=torch.view_as_complex(pred.float().contiguous().view(len(pg),RANK,2))*self.scale
        delta=self.basis.synthesis(coeff)
        # Bound the total write to four per cent of the original PGT2 RMS.
        delta=delta*(.04/rms(delta)).clamp_max(1.)
        return pg+rot*norm*delta


class Block(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,h),nn.GELU(),nn.Linear(h,h))

    def forward(self,x):
        return x+.25*self.net(x)


class Teacher(nn.Module):
    def __init__(self,arm,width=WIDTH):
        super().__init__()
        check(arm in ARMS,"unknown teacher")
        self.arm=arm
        self.context=nn.Sequential(nn.Linear(DIM-128,512),nn.SiLU(),nn.Linear(512,64),nn.LayerNorm(64))
        self.physical=nn.Linear(64,3)
        self.stem=nn.Linear(DIM,width)
        self.modulate=nn.Linear(64,width*2)
        self.body=nn.Sequential(*[Block(width) for _ in range(6)],nn.LayerNorm(width))
        self.output=nn.Linear(width,128)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def residual(self,hidden,code,x):
        gain,bias=self.modulate(code).chunk(2,1)
        value=hidden*(1.+.25*gain.tanh())+.25*bias
        out=.35*self.output(self.body(value)).tanh()
        if self.arm=="GAIN":
            from carrier import gain_only
            out=gain_only(out,x)
        return out

    def forward(self,x):
        return self.residual(self.stem(x),self.context(x[:,128:]),x)

    def objective(self,x,target,weight,tx,rx,phy):
        # One logical batch, 40 packets x (clean, shared, independent, third).
        h=self.stem(x)
        c=self.context(x[:,128:])
        out=self.residual(h,c,x)
        if CARRIER:
            from carrier import target_for,regularizer
            target=target_for(self.arm,target)
            weight,gradient=weight.chunk(2,1)
        adj=1. if self.arm=="IQ" else .5+.5*weight
        cost=F.smooth_l1_loss(out,target,beta=.12,reduction="none")
        fit=(adj*cost).mean()
        keep=out[::4].square().mean()+.1*out.square().mean()
        code=c.view(40,4,-1)[:,1:]
        signal=F.smooth_l1_loss(self.physical(code),phy)
        swap=tx_gap=rx_gap=fit.new_zeros(())
        if self.arm not in ("IQ","SENSE"):
            shared=code[:,0]
            other=shared.reshape(10,4,-1).roll(2,1).reshape(40,-1)
            alt=self.residual(h[1::4],other,x[1::4])
            swap=(F.smooth_l1_loss(alt,target[1::4],beta=.12,reduction="none")*adj[1::4]).mean()
            # The four labelled corner codes alone share channel and session at view 0.
            # TX invariance is measured at equal RX, RX invariance at equal TX.
            tx_gap,rx_gap=rectangle(shared,tx,rx)
        anti_tx=tx_gap if self.arm in ("NOTX","BOTH","DUAL","SPREAD") else 0.
        anti_rx=rx_gap if self.arm in ("NORX","BOTH","DUAL","SPREAD") else 0.
        loss=fit+.35*keep+.03*signal+.25*swap+.02*(anti_tx+anti_rx)
        extra=regularizer(self.arm,code,out,gradient) if CARRIER else fit.new_zeros(())
        loss=loss+extra
        return loss,torch.stack((loss,fit,keep,signal,swap,tx_gap,rx_gap,extra)).detach()


def rectangle(shared,tx,rx):
    # Pair weights are zero outside the verified 2 x 2 L_s rectangle.
    labeled=(tx>=0)[:,None]&(tx>=0)[None,:]
    same_rx=rx[:,None]==rx[None,:]
    same_tx=tx[:,None]==tx[None,:]
    d=(shared[:,None]-shared[None,:]).square().mean(-1)
    return (d*(labeled&same_rx&~same_tx)).sum()/4,(d*(labeled&same_tx&~same_rx)).sum()/4


def load_teacher(arm):
    folder=ROOT/arm
    cfg=read(folder/"frozen.json")
    state=torch.load(folder/"teacher.pt",map_location="cpu",weights_only=True)
    check(MODAL and (state["run"],state["side"],state["arm"],state["parent"])==
          (RUN,SIDE,arm,str(PARENTS[SIDE]/"final.pt")) and cfg["step"]==6*BATCHES[SIDE]
          and cfg["source"]["side"]==SIDE and cfg["cycle"]==CYCLE and cfg["query_reads"]==0,
          "wrong modal teacher")
    model=Teacher(arm)
    model.load_state_dict(state["teacher"],strict=True)
    return model.cuda().eval().requires_grad_(False)


class Portfolio:
    def __init__(self,api,heads,validation=False):
        self.base=foundation(SIDE,"cuda")
        self.frame=Frame(api,self.base)
        self.heads=heads
        if validation:
            from train import guidance
            _,self.exact=guidance(api,SIDE)

    def single(self,arm,y):
        x,ctx=self.frame.encode(y)
        return self.frame.render(ctx,self.heads[arm](x))

    def __call__(self,y):
        x,ctx=self.frame.encode(y)
        pg,_,_,tc,out=ctx
        waves=[self.frame.render(ctx,m(x)) for m in self.heads.values()]
        return torch.stack((pg,y,tc,out,*waves),1),x,None


def outputs():
    # Fixed row indices in the shared predictor. No learned gate or PAMF in deployment.
    return {a:(lambda x,p,j=i:torch.full((len(x),),j,dtype=torch.long,device=x.device))
            for i,a in enumerate(ARMS,4)}


def deploy(arm):
    from common import reader_api
    port=Portfolio(reader_api(SIDE),{arm:load_teacher(arm)})
    @torch.no_grad()
    def restore(y):
        check(y.ndim==2 and y.shape[1]==N[SIDE] and y.dtype==torch.complex64,"bad IQ")
        return port.single(arm,y)
    return restore
