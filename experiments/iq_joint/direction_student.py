"""A tied frame network predicts a local differential, action size and repair probability."""
import inspect
import torch
from torch import nn
from torch.nn import functional as F
from panel import DIRECTION_ARMS as ARMS
from noise_reentry import Recovery as Parent
from sample_field import rms
from noise_response import energy

# Frame domain, matched redraw objective, low-rank modulation, oriented fields.
DESIGNS=((False,False,False,False),(False,True,False,False),
         (True,False,False,False),(True,True,False,False),
         (True,False,True,False),(True,True,True,False),
         (True,False,True,True),(True,True,True,True))


def first(key):
    if key not in ARMS:
        raise ValueError("Invalid direction learner")
    return ARMS[ARMS.index(key)&~1]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+2]


def config(key):
    dsp,twins,rank,orient=DESIGNS[ARMS.index(first(key))//2]
    return dict(dsp=dsp,twins=twins,rank=rank,orient=orient,guard=key!=first(key))


def pack(z):
    return torch.view_as_real(z).reshape(len(z),-1,256,2).transpose(-1,-2).contiguous()


def unpack(d):
    return torch.view_as_complex(d.transpose(-1,-2).contiguous()).flatten(1)


class Analysis(nn.Module):
    """Fixed source-calibrated signal processing, no classifier or PAMF parameters."""
    def __init__(self,n):
        super().__init__()
        if n not in (256,8192):
            raise ValueError("Unexpected aperture")
        self.n=n
        if n==8192:
            for k,shape,dtype in (("matrix",(1250,384),torch.float32),("crop",(8,1250),torch.long),
                    ("edges",(8,48),torch.long),("grid",(432,),torch.float64),
                    ("inv",(432,),torch.complex128),("center",(6,2,256),torch.float32),
                    ("den",(6,2,256),torch.float32)):
                self.register_buffer(k,torch.zeros(shape,dtype=dtype))

    @torch.no_grad()
    def bind(self,project):
        if self.n==8192:
            constants=inspect.getclosurevars(project).nonlocals
            for k,buf in self.named_buffers():
                t=constants[k]
                if t.dtype!=buf.dtype or t.numel()!=buf.numel():
                    raise ValueError("Incompatible analysis constant "+k)
                buf.copy_(t.reshape_as(buf))
        return self

    def forward(self,z):
        if z.ndim!=2 or z.shape[1]!=self.n:
            raise ValueError("Wrong side or packet length")
        if self.n==256:
            return pack(z)
        x=z[:,self.crop]
        c=torch.complex(x.real.contiguous()@self.matrix,x.imag.contiguous()@self.matrix)
        x=torch.cat((c,z[:,self.edges]),-1)*self.inv
        mid=x[:,:,:384]
        k=((torch.fft.fft(mid).abs().argmax(-1)+192)%384-192).double()*1000
        delta=(mid[:,:,36:]*mid[:,:,:-36].conj()).mean(-1)
        lag=36/384000
        hz=k+torch.angle(delta*torch.exp(-2j*torch.pi*k*lag))/(2*torch.pi*lag)
        a=x*torch.exp(-2j*torch.pi*hz[:,:,None]*self.grid)
        r=a/a[:,:,:384].mean(-1,keepdim=True)-1
        first,mean=r[:,0],r[:,1:7].mean(1)
        parts=[torch.cat((b[:,384:408],b[:,i:i+208],b[:,408:]),1)
               for b in (first,mean,first-mean) for i in (0,176)]
        iq=torch.view_as_real(torch.stack(parts,1)).transpose(-1,-2).float()
        t=torch.asinh((iq-self.center)/self.den)
        return t/t.square().sum(2,keepdim=True).mean(-1,keepdim=True).clamp_min(1.e-12).sqrt()


class Block(nn.Module):
    def __init__(self,w,lag):
        super().__init__()
        self.lag=lag
        self.norm=nn.LayerNorm(w)
        self.mix=nn.Sequential(nn.Linear(w*5,w),nn.SiLU(),nn.Linear(w,w))

    def forward(self,x):
        z=self.norm(x)
        l=self.lag
        left=F.pad(z[:,:,:-l],(0,0,l,0))
        right=F.pad(z[:,:,l:],(0,0,0,l))
        view=z.mean(2,True).expand_as(z)
        common=z.mean(1,True).expand_as(z)
        return x+self.mix(torch.cat((left,z,right,view,common),-1))


class Predictor(nn.Module):
    def __init__(self,rank):
        super().__init__()
        w=96
        self.embed=nn.Linear(16*4,w)
        self.position=nn.Parameter(torch.zeros(1,1,16,w))
        self.views=nn.Parameter(torch.zeros(1,32,1,w))
        self.blocks=nn.Sequential(*[Block(w,l) for l in (1,2,4,8)],nn.LayerNorm(w))
        self.out=nn.Linear(w,32)
        self.read=nn.Sequential(nn.Linear(2*w,w),nn.SiLU(),nn.Linear(w,2))
        self.register_buffer("center",torch.zeros(()))
        if rank:
            self.down=nn.Linear(w,12,bias=False)
            self.control=nn.Linear(2*w,12)
            self.up=nn.Linear(12,32,bias=False)
        self.rank=rank

    def forward(self,obs,prior):
        b,s=obs.shape[:2]
        t=torch.cat((obs,prior),2).reshape(b,s,4,16,16).transpose(2,3).flatten(3)
        h=self.blocks(self.embed(t)+self.position+self.views[:,:s])
        summary=torch.cat((h.mean((1,2)),h.amax((1,2))),1)
        u=self.out(h)
        if self.rank:
            u=u+self.up(self.down(h)*self.control(summary).tanh()[:,None,None])
        field=u.reshape(b,s,16,2,16).transpose(2,3).reshape(b,s,2,256)
        score,offset=self.read(summary).unbind(1)
        return field,score,self.center+offset


def decode(z,direction,probability,log_size,key):
    strength=probability
    if config(key)["guard"]:
        strength=(probability>=.5).to(z.real.dtype)
    change=strength*log_size.clamp(-18.,0.).exp()
    unit=direction/energy(direction).sqrt().clamp_min(1.e-15)[:,None]
    return z+change[:,None]*rms(z)*unit


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        self.key=key
        self.base=Parent("NRE0",n)
        self.dsp=Analysis(n)
        self.head=Predictor(config(key)["rank"])

    def action(self,y,z):
        cfg=config(self.key)
        if cfg["dsp"]:
            # Differentiate the fixed IQ transform only, not a classifier.
            with torch.inference_mode(False),torch.enable_grad():
                u=z.detach().clone().requires_grad_(True)
                prior=self.dsp(u)
                with torch.no_grad():
                    field,score,size=self.head(self.dsp(y/rms(y)),prior.detach())
                native=torch.autograd.grad(prior,u,field)[0]
        else:
            field,score,size=self.head(pack(y/rms(y)),pack(z/rms(z)))
            native=unpack(field)
        return native,score.sigmoid(),size

    def forward(self,y):
        z=self.base.baseline(y)
        return decode(z,*self.action(y,z),self.key)


def unit_field(u):
    return F.normalize(u.flatten(1),dim=1,eps=1.e-12)


def objective(pred,target,need,size,confidence,cfg):
    field,logit,estimate=pred
    u=unit_field(field)
    v=unit_field(target)
    # On a correct reference the opposite margin direction represents the same
    # boundary orientation. The probability head still learns to keep that packet.
    if cfg["orient"]:
        v=torch.where(need[:,None],v,-v)
    valid=need if not cfg["orient"] else torch.ones_like(need)
    w=confidence*valid.float()
    fit=(1-(u*v).sum(1))
    alignment=(fit*w).sum()/w.sum().clamp_min(1.e-6)
    ce=F.binary_cross_entropy_with_logits(logit,need.float())
    reg=F.smooth_l1_loss(estimate,size,reduction="none")
    mag=(reg*need).sum()/need.sum().clamp_min(1)
    pair=ce.new_zeros(())
    if cfg["twins"]:
        a,b=slice(0,24),slice(24,48)
        # A paired contrast on field changes avoids penalizing directions common
        # to both noise realizations. Demand a gap proportional to their difference.
        gap=1-(v[a]*v[b]).sum(1)
        margin=((u[a]-u[b])*(v[a]-v[b])).sum(1)
        both=(valid[a]&valid[b]).float()
        match=((.25*gap-margin).relu()*both).sum()/both.sum().clamp_min(1)
        switch=need[a].float()-need[b].float()
        order=(1-switch*(logit[a]-logit[b])).relu()*switch.abs()
        pair=match+order.sum()/switch.abs().sum().clamp_min(1)
    loss=alignment+.25*mag+.5*ce+.2*pair
    return loss,torch.stack((loss.detach(),alignment.detach(),mag.detach(),ce.detach(),pair.detach()))
