"""RPA7 and NLM3 cycle fields on the aligned PGT2, plus CMX/CAG-style readouts."""
import torch
from torch import nn
from torch.nn import functional as F

from common import BASE, CYCLE, BATCHES, N, RUN, SIDE, PERIODIC, PERIODIC_ARMS, check, read
from inherited import PARENTS,foundation,rms
from consensus import Portfolio as Probes,PERIOD,directions,project,limit,agreement,coherent,real_gain
from carrier import reference_rotation

ROOT=BASE/SIDE
ARMS=PERIODIC_ARMS
FITS=ARMS[:3]
SOURCE=dict(zip(ARMS,(*FITS,"RPA","PEER","PEER")))
A=len(ARMS)+4
SEED=2026122401
WIDTH=96


def align(x,ref):
    phase=(ref*x.conj()).mean(1,keepdim=True).angle()
    return x*torch.polar(torch.ones_like(phase),phase)


def lag(z,k):
    return F.pad(z[:,:-k],(k,0)) if k>0 else F.pad(z[:,-k:],(0,-k))


class CycleBlock(nn.Module):
    def __init__(self,dilation,peer):
        super().__init__()
        self.peer=peer
        self.norm=nn.GroupNorm(8,WIDTH)
        self.local=nn.Conv1d(WIDTH,WIDTH,5,padding=2*dilation,dilation=dilation,groups=WIDTH)
        self.pool=nn.Sequential(nn.Conv1d(2*WIDTH,WIDTH,1),nn.SiLU(),nn.Conv1d(WIDTH,2*WIDTH,1))
        self.mix=nn.Conv1d(WIDTH,WIDTH,1)

    def aggregate(self,h,period):
        n=h.size(-1)
        a=F.pad(h,(0,(-n)%period)).reshape(len(h),WIDTH,-1,period)
        if not self.peer:
            count=n//period+(torch.arange(period,device=h.device)<n%period).float()
            return (a.sum(2)/count).repeat(1,1,a.size(2))[...,:n]
        v=a.permute(0,3,2,1)
        m=v.size(2)
        valid=torch.arange(period*m,device=h.device).view(m,period).T<n
        blocked=torch.eye(m,device=h.device,dtype=torch.bool)|~valid[:,None,:]
        unit=F.normalize(v,dim=-1,eps=1.e-6)
        weights=((unit@unit.transpose(-1,-2))*4).masked_fill(blocked,-torch.inf).softmax(-1)
        return (weights@v).permute(0,3,2,1).reshape(len(h),WIDTH,-1)[...,:n]

    def forward(self,x,period):
        h=self.norm(x)
        peer=self.aggregate(h,period)
        step,gate=self.pool(torch.cat((self.local(h),peer),1)).chunk(2,1)
        return x+self.mix(step*gate.sigmoid())


class Field(nn.Module):
    def __init__(self,key):
        super().__init__()
        check(key in FITS,"not a fitting arm")
        self.key=key
        self.period=PERIOD[N[SIDE]]
        self.input=nn.Conv1d(80,WIDTH,1)
        self.blocks=nn.ModuleList(CycleBlock(d,key=="PEER") for d in (1,2,4,8,2,1))
        self.head=nn.Sequential(nn.GroupNorm(8,WIDTH),nn.SiLU(),nn.Conv1d(WIDTH,16,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,data):
        y,initial,obs,tc,full,z=data
        scale=rms(z)
        u=z/scale
        carrier=u/(u.abs()+.04)
        # Replace the old 24-sample alternative reference with the actual PGT2 estimate.
        stack=torch.stack((u,align(y/rms(y),u),align(initial/rms(initial),u),
            (obs-z)/scale,(tc-obs)/scale,(full-tc)/scale,(z-full)/scale,
            lag(u,self.period),lag(u,-self.period),lag(u,1)-lag(u,-1)),1)
        h=torch.view_as_real(stack*carrier[:,None].conj()).movedim(-1,2)
        h=self.input(h.reshape(len(z),20,-1,4).transpose(2,3).reshape(len(z),80,-1))
        for block in self.blocks:
            h=block(h,self.period//4)
        logits=self.head(h).reshape(len(z),4,4,-1).transpose(2,3).reshape(len(z),4,-1)
        c=torch.complex(logits[:,0],logits[:,1])
        e=torch.complex(logits[:,2],logits[:,3])
        innovation=u-.5*(lag(u,1)+lag(u,-1))
        delta=.06*(c*carrier+e*innovation)
        delta=project(u,delta,False)
        if self.key=="GAIN":
            delta=real_gain(u,delta)
        return scale*delta*(.12/rms(delta)).clamp_max(1.)


@torch.no_grad()
def stages(api,base,y):
    packet=api.gain.packet(base,y)
    full,v,_,_=packet
    tc=full-v[:,2]-v[:,3]
    obs=tc-v[:,1]
    return y,obs-v[:,0],obs,tc,full,api.render(packet,base.adjust,base.recipe)


def objective(field,parts,clean,extra,which,guide,progress):
    # Each physical packet: clean, shared, independent, extra.
    z=parts[-1]
    drift=field(parts)
    output=z+drift
    n=len(clean)
    with torch.no_grad():
        x=clean/rms(clean)
        ref=x.repeat_interleave(4,0)
        rotation=reference_rotation(z,ref)
        base=guide(z)[0]
        scores,h0=guide(clean)
        confidence,label=scores.softmax(1).max(1)
        trust=confidence.square().repeat_interleave(4)
        label=label.repeat_interleave(4)
        mask=F.one_hot(label,num_classes=scores.size(1)).bool()
    matched=align((output/rms(output))*rotation,ref)
    diff=(matched-ref).abs().square().mean(-1).view(n,4)
    wave=diff[:,1:].mean()
    keep=diff[:,0].mean()
    views=matched.view(n,4,-1)
    paired=views[torch.arange(n,device=z.device),1+which.clamp_min(0)]
    same=(paired-views[:,3]).abs().square().mean(-1)
    # Fixed normalization across microbatches uses the planned 50% extra-noise rate.
    twin=(same*(extra==0)).mean()*2.
    def spectrum(t):
        return (torch.fft.fft(t,norm="ortho").abs()+.03).log()
    shape=F.smooth_l1_loss(spectrum(matched),spectrum(ref),beta=.2)
    step=rms(drift)/rms(z)
    loss=wave+.35*twin+.60*keep+.08*shape+.05*step.square().mean()
    logits,h=guide(output)
    def margin(t):
        return t.gather(1,label[:,None]).flatten()-t.masked_fill(mask,-torch.inf).amax(1)
    soft=(trust*F.kl_div((logits/2).log_softmax(1),(scores.repeat_interleave(4,0)/2).softmax(1),
                           reduction="none").sum(1)*4).mean()
    protect=(trust*F.softplus(margin(base).clamp(.75,2.)-margin(logits))).mean()
    feat=(1-F.cosine_similarity(h.flatten(1),h0.flatten(1).repeat_interleave(4,0))).mean()
    loss=loss+min(1.,progress/.20)*(.035*soft+.060*protect+.12*feat)
    return loss,torch.stack((loss,wave,twin,keep,shape,soft,protect,feat,step.mean())).detach()


def outputs():
    return {a:(lambda x,p,j=i:torch.full((len(x),),j,dtype=torch.long,device=x.device))
            for i,a in enumerate(ARMS,4)}


class Portfolio(Probes):
    def __init__(self,api,parent,fields):
        super().__init__(api,parent,directions(N[SIDE]).to(next(parent.parameters()).device))
        self.fields=fields

    def restored(self,y,parts,arms):
        z=parts[-1]
        needed={SOURCE[a] for a in arms}
        delta={key:field(parts) for key,field in self.fields.items() if key in needed}
        if any(a not in FITS for a in arms):
            b,protect=self.response(y,z)
            w=coherent(z)
            if "CMX" in arms:
                delta["CMX"]=w*delta["RPA"]+(1-w)*b
            if "CAG" in arms or "SAFE" in arms:
                mix=w*delta["PEER"]+(1-w)*b
                a=self.second(z)
                local=agreement(a,mix,rms(z))
                delta["CAG"]=mix+limit(project(z,local*.5*(a+mix)),rms(z),.02)
                delta["SAFE"]=protect*limit(project(z,local*mix),rms(z),.02)
        return {k:z+delta[k] for k in arms}

    def single(self,arm,y):
        check(arm in ARMS and y.ndim==2 and y.size(1)==N[SIDE] and y.dtype==torch.complex64,
              "bad input or arm")
        return self.restored(y,stages(self.api,self.base,y),(arm,))[arm]

    def __call__(self,y):
        parts=stages(self.api,self.base,y)
        z=parts[-1]
        rows=self.restored(y,parts,ARMS)
        return torch.stack((z,y,parts[3],parts[4],*(rows[a] for a in ARMS)),1),z,None


def restore_field(state,arm,device):
    check(PERIODIC and arm in ARMS and
          (state["run"],state["side"],state["key"],state["parent"],state["cycle"],state["step"])==
          (RUN,SIDE,SOURCE[arm],str(PARENTS[SIDE]/"final.pt"),CYCLE,6*BATCHES[SIDE]),"wrong field")
    net=Field(SOURCE[arm])
    net.load_state_dict(state["field"],strict=True)
    return net.to(device).eval().requires_grad_(False)


def load(api,arms=ARMS):
    fields={}
    for arm in arms:
        key=SOURCE[arm]
        cfg=read(ROOT/arm/"frozen.json")
        check(cfg["query_reads"]==0 and cfg["source"]["arm"]==arm and cfg["step"]==6*BATCHES[SIDE],"unfrozen")
        if key not in fields:
            state=torch.load(ROOT/key/"teacher.pt",map_location="cpu",weights_only=True)
            fields[key]=restore_field(state,arm,"cuda")
    return Portfolio(api,foundation(SIDE,"cuda"),fields)


def deploy(arm):
    from common import reader_api
    port=load(reader_api(SIDE),(arm,))
    @torch.no_grad()
    def restore(y):
        return port.single(arm,y)
    return restore
