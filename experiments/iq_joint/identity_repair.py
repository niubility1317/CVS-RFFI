"""Direct IQ reconstruction, with paired fingerprint constraints only during fitting."""
import torch
from torch import nn
from torch.nn import functional as F
from noise_reentry import Recovery as Parent
from noise_response import Filter,WIDTH,PATCH,basis,rms,energy
from fingerprint_preserve import margin,SEQ,TIME,PA,JOINT
from panel import IDENTITY_ARMS as ARMS

RULES=("physical","KL","keep","rescue","both","joint","uniform","paired")


def first(key):
    if key not in ARMS:
        raise ValueError("Unknown fingerprint intervention")
    return key


def design(key):
    return RULES[ARMS.index(first(key))]


class Editor(nn.Module):
    """The additive innovations are not confined to the span of the noisy inputs."""
    def __init__(self):
        super().__init__()
        self.enc=nn.ModuleList([Filter(),Filter()])
        self.out=nn.ModuleList([nn.Sequential(nn.Linear(2*WIDTH,WIDTH),nn.SiLU(),
                                nn.Linear(WIDTH,8*PATCH)) for _ in range(2)])
        for layer in self.out:
            nn.init.zeros_(layer[-1].weight)
            nn.init.zeros_(layer[-1].bias)

    def field(self,i,x,a,b):
        code=torch.cat((a,b.mean(1,True).expand_as(a)),2)
        c=self.out[i](code).reshape(len(x),-1,4,PATCH,2).transpose(1,2)
        gain,image,noise,free=torch.view_as_complex(c.contiguous()).flatten(2).unbind(1)
        z=x[:,1]
        return .1*(gain*z+image*z.conj()+free)+noise*x[:,4]

    def forward(self,x):
        f=torch.fft.fft(x,norm="ortho")
        a,b=self.enc[0](x),self.enc[1](f)
        return self.field(0,x,a,b)+torch.fft.ifft(self.field(1,f,b,a),norm="ortho")


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        self.key=first(key)
        self.base=Parent("NRE0",n)
        self.head=Editor()

    def components(self,y):
        z,a,c=self.base.baseline(y,estimate=True)
        u=basis(y,z,a.mean(0),c.mean(0))
        return z,z+rms(z)*self.head(u)

    def forward(self,y,*,omit=""):
        if omit=="prior":
            return self.base.baseline(y)
        if omit=="anchor":
            return self.base.base.unit.spectral.base(y)
        return self.components(y)[1]


def physical(output,prior,target,scale):
    residual=(output-target)/scale
    change=(output-prior)/scale
    denom=energy((prior-target)/scale)+.01
    per=(energy(residual)+.5*energy(change))/denom
    # Remove differences specific to the two noise realizations in output coordinates.
    a,b=slice(0,24),slice(24,48)
    twin=energy((output[a]-output[b])/(.5*(scale[a]+scale[b])))/(denom[a]+denom[b])
    return per.mean()+.25*twin.mean()


def strata(clean,raw,prior,no_noise,code):
    confidence,label=clean.softmax(1).max(1)
    mr=margin(raw,label)
    mz=margin(prior,label)
    mt=margin(clean,label).clamp(0.,3.)
    # Preserve good outputs and restore those on which the raw identity was lost.
    # When both disagree, independent agreement on the no-added-noise branch
    # strengthens the teacher. Never use a transmitter label.
    keep=(mr>0)|(mz>0)
    rescue=~keep
    floor=torch.minimum(torch.maximum(mr,mz).relu(),mt)
    aim=torch.where(keep,floor,mt)
    weight=confidence*torch.where(rescue&(no_noise!=label),.25,1.)
    kind=torch.where(code==24,4,2*(mr>0).long()+(mz>0).long())
    return label,aim,weight,kind


def identity(rule,pred,targets):
    clean,features,importance,label,aim,weight,kind=targets
    logits,h,acts=pred[:3]
    if rule=="KL":
        return F.kl_div(logits.log_softmax(1),clean.softmax(1),reduction="none").sum(1)*weight
    active=(kind!=0 if rule=="keep" else kind==0 if rule=="rescue" else torch.ones_like(kind,dtype=torch.bool))
    short=(aim-margin(logits,label)).relu()
    cost=F.smooth_l1_loss(short,torch.zeros_like(short),reduction="none")*active
    if rule=="joint":
        cost=cost+1-F.cosine_similarity(h,features[:,:,JOINT].mean(1))
    if rule in ("uniform","paired"):
        errors=1-F.cosine_similarity(acts[:,:,[SEQ,TIME,PA]],features[:,:,1:],dim=3)
        if rule=="paired":
            errors=errors*importance[:,None]
        cost=cost+errors.mean((1,2))
    return cost*weight


def balance(kind):
    # Per-example weights, computed before chunking. Empty strata contribute zero.
    counts=torch.bincount(kind,minlength=5)
    return 1./(counts[kind].float()*(counts>0).sum())


def gradient(rule,reader,project,proposed,targets):
    weight=balance(targets[-1])
    gradients=[]
    loss=proposed.real.new_zeros(())
    for pos in range(0,len(proposed),25):
        sl=slice(pos,pos+25)
        with torch.enable_grad():
            u=proposed[sl].detach().requires_grad_(True)
            costs=identity(rule,reader(project(u)),[t[sl] for t in targets])
            value=(costs*weight[sl]).sum()
            gradients.append(torch.autograd.grad(value,u)[0])
        loss+=value.detach()
    return loss,torch.cat(gradients)
