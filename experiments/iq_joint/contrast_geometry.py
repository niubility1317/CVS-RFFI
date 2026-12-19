"""Single-packet, segment-resolved comparison of four frozen waveforms."""
import itertools
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import native_pair as fixed
from panel import CONTRAST_GEOMETRY_ARMS as ARMS

N=3
GENERATOR="NPR40"
PAIRS=tuple(itertools.combinations(range(4),2))
LEFT,RIGHT=zip(*PAIRS)
RULES=("gain","events","conditional","reference","projection","tournament","protected","both_parents")
LAYERS=((0,1,2,3),)*3+((0,),(0,2),(0,1,2,3))


def first(key):
    return ARMS[ARMS.index(key)//8*8]


def group(key):
    j=ARMS.index(first(key))
    return ARMS[j:j+8]


def config(key):
    i=ARMS.index(key)//8
    return dict(layers=list(LAYERS[i]),difference=i>0,twin=i>=2,replay=i==5)


class Frames(nn.Module):
    """Fixed packet DSP. Only source normalization buffers are fitted outside this module."""
    def __init__(self,n):
        super().__init__()
        if n not in (256,8192):
            raise ValueError("Unsupported packet length")
        self.n=n
        if n==256:
            return
        from scipy.signal import resample_poly
        matrix=resample_poly(np.eye(1250,dtype=np.float32),48,125,axis=1)[:,48:432]
        start=np.arange(8)[:,None]*1024
        crop=np.abs(start+12-125+np.arange(1250))
        crop=np.where(crop>=n,2*n-2-crop,crop)
        edges=start+np.r_[:24,1000:1024]
        grid=np.r_[12+np.arange(384)*1000/384,:24,1000:1024]*1e-6
        inverse=np.exp(-2j*np.pi*125000*(grid*grid/.002048-grid/2)).astype(np.complex64)
        for k,v in dict(matrix=matrix,crop=crop,edges=edges,grid=grid,inverse=inverse.astype(np.complex128)).items():
            self.register_buffer(k,torch.frombuffer(bytearray(np.ascontiguousarray(v).tobytes()),dtype=dict(float32=torch.float32,
                int64=torch.int64,float64=torch.float64,complex128=torch.complex128)[v.dtype.name]).reshape(v.shape))
        self.register_buffer("center",torch.zeros(6,2,256))
        self.register_buffer("scale",torch.zeros(6,2,256))

    def forward(self,y):
        if y.ndim!=2 or y.size(-1)!=self.n:
            raise ValueError("Packet and source contract disagree")
        if self.n==256:
            return torch.view_as_real(y).transpose(1,2)[:,None]
        x=y[:,self.crop]
        c=torch.complex(x.real.contiguous()@self.matrix,x.imag.contiguous()@self.matrix)
        x=torch.cat((c,y[:,self.edges]),-1)*self.inverse
        mid=x[:,:,:384]
        k=((torch.fft.fft(mid).abs().argmax(-1)+192)%384-192).double()*1000
        step=(mid[:,:,36:]*mid[:,:,:-36].conj()).mean(-1)
        lag=36/384000
        hz=k+torch.angle(step*torch.exp(-2j*torch.pi*k*lag))/(2*torch.pi*lag)
        aligned=x*torch.exp(-2j*torch.pi*hz[:,:,None]*self.grid)
        res=aligned/aligned[:,:,:384].mean(-1,keepdim=True)-1
        onset,repeat=res[:,0],res[:,1:7].mean(1)
        views=[torch.cat((w[:,384:408],w[:,j:j+208],w[:,408:]),1)
               for w in (onset,repeat,onset-repeat) for j in (0,176)]
        iq=torch.view_as_real(torch.stack(views,1)).transpose(-1,-2).float()
        z=torch.asinh((iq-self.center)/self.scale)
        return z/z.square().sum(2,keepdim=True).mean(-1,keepdim=True).clamp_min(1.e-12).sqrt()


def conv(c,d,k,stride):
    return nn.Sequential(nn.Conv1d(c,d,k,stride,padding=k//2,bias=False),nn.GroupNorm(8,d),nn.SiLU())


def trunk(c):
    return nn.Sequential(conv(c,32,9,2),conv(32,48,7,2),conv(48,64,5,2),conv(64,80,5,2),
                         nn.Flatten(),nn.Linear(80*16,192),nn.LayerNorm(192),nn.SiLU())


def compare(t):
    return t[:,RIGHT]-t[:,LEFT]


class PairGeometry(nn.Module):
    def __init__(self):
        super().__init__()
        self.wave=trunk(4)
        self.edit=trunk(6)
        self.pos=nn.Parameter(.01*torch.randn(1,1,6,192))
        self.reference=nn.Sequential(nn.Linear(4*192,256),nn.SiLU(),nn.Linear(256,640))
        self.endpoint=nn.Linear(192,640)
        self.response=nn.Sequential(nn.Linear(3*192+1,256),nn.SiLU(),nn.Linear(256,640))
        self.local=nn.Sequential(nn.Linear(4*192+1+12,192),nn.LayerNorm(192),nn.SiLU())
        self.weight=nn.Linear(192,1)
        self.readout=nn.Sequential(nn.Linear(384+6,192),nn.SiLU(),nn.Linear(192,9))
        self.clean=nn.Linear(192,1)

    def forward(self,frames):
        b,_,s,_,_=frames.shape
        x=frames.flatten(0,2)
        z=self.wave(torch.cat((x,torch.diff(x,dim=-1,prepend=x[:,:,:1])),1))
        z=z.view(b,4,s,192)+self.pos[:,:,:s]
        # Retain each native segment until after clean-reference and displacement supervision.
        a=z[:,:1].expand(-1,3,-1,-1)
        c=z[:,1:]
        base=frames[:,:1].expand(-1,3,-1,-1,-1)
        d=frames[:,1:]-base
        amp=d.square().mean((-1,-2)).clamp_min(1.e-12).sqrt()
        dz=d/(amp[...,None,None]+.002)
        u=self.edit(torch.cat((base,frames[:,1:],dz),3).flatten(0,2)).view(b,3,s,192)
        inputs=torch.cat((a,c-a,u,torch.log(amp+.002)[...,None]),-1)
        raw=self.endpoint(z[:,:1]).view(b,1,s,4,160)
        anchor=F.normalize(raw,dim=-1)
        delta=self.response(inputs).view(b,3,s,4,160)
        gain=(amp/(amp+.02))[...,None,None]
        candidates=F.normalize(anchor+gain*delta,dim=-1)
        feat=torch.cat((anchor,candidates),1)
        clean=F.normalize(self.reference(z.transpose(1,2).flatten(2)).view(b,s,4,160),dim=-1)
        delta=compare(feat)
        proxy=(delta*clean[:,None]).sum(-1)
        length=delta.norm(dim=-1)
        context=torch.cat((proxy,proxy/(.02+length),length),-1)
        lhs,rhs=z[:,LEFT],z[:,RIGHT]
        edits=torch.cat((torch.zeros_like(u[:,:1]),u),1)
        v=compare(edits)
        size=compare(frames).square().mean((-1,-2)).add(1.e-8).sqrt()
        local=self.local(torch.cat((lhs,rhs,rhs-lhs,v,size[...,None],context.detach()),-1))
        pooled=(local*self.weight(local).softmax(2)).sum(2)
        tag=torch.eye(6,device=x.device)[None].expand(b,-1,-1)
        scores=self.readout(torch.cat((pooled,local.amax(2),tag),-1))
        gain,events,direction,projection=scores.split((3,4,1,1),-1)
        return dict(gain=gain,events=events,direction=direction.squeeze(-1),projection=projection.squeeze(-1),
                    clean=self.clean(z[:,1].mean(1))[:,0],features=feat,reference=clean,proxy=proxy)


def tournament(pair):
    # For a candidate, the minimum signed advantage over every other waveform.
    p,q,r,s,t,u=pair.unbind(1)
    return torch.stack((torch.minimum(p,torch.minimum(-s,-t)),
                        torch.minimum(q,torch.minimum(s,-u)),
                        torch.minimum(r,torch.minimum(t,u))),1)


def both_parents(pair):
    # Keep the raw alternative available. A synthesized wave must also beat raw IQ.
    p,q,r,s,t,_=pair.unbind(1)
    return torch.stack((p,torch.minimum(q,s),torch.minimum(r,t)),1)


def decision_values(out,key):
    _,pos,neg=out["gain"].softmax(-1).unbind(-1)
    _,fixed,hurt,_=out["events"].softmax(-1).unbind(-1)
    gain=pos-neg
    events=fixed-hurt
    direction=torch.tanh(.5*out["direction"])
    advantage=(fixed+hurt)*direction
    reference=out["proxy"][:,:,:,config(key)["layers"]].mean((2,3))
    projection=out["projection"].tanh()
    safe=(events>0)&(gain>0)&(projection>0)&(out["clean"][:,None]<0)
    guard=torch.where(safe,advantage,torch.zeros_like(advantage))
    values=(gain,events,advantage,reference,projection,tournament(advantage),guard,both_parents(guard))
    return torch.stack([v[:,:3] for v in values],2)


def select(key,values):
    value,index=values[:,:,ARMS.index(key)%8].max(1)
    return torch.where(value>0,index+1,0)


def choose(key,a,waves,values):
    idx=select(key,values)
    v=waves[torch.arange(len(a),device=a.device),(idx-1).clamp_min(0)]
    return torch.where(idx[:,None]>0,v,a),idx[:,None].float()


class Recovery(nn.Module):
    def __init__(self,key,n,parent=None):
        super().__init__()
        first(key)
        self.key=key
        self.parent=fixed.Recovery(GENERATOR,n) if parent is None else parent
        self.parent.editor.risk=nn.Identity()
        self.parent.eval().requires_grad_(False)
        self.frames=Frames(n)
        self.editor=PairGeometry()

    def encode(self,a,waves):
        x=self.frames(torch.cat((a[:,None],waves),1).flatten(0,1))
        return x.view(len(a),4,-1,2,256)

    @torch.no_grad()
    def proposals(self,y):
        a=self.parent.parent(y)
        waves=self.parent.editor.synthesis(y,a)[0]
        out=self.editor(self.encode(a,waves))
        return a,waves,decision_values(out,self.key)

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]
