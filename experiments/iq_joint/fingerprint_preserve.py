"""Physically anchored waveform editor and frozen PAMF feature supervision."""
import torch
from torch import nn
from torch.nn import functional as F
import bindings as b
from coherent_consensus import phase_tie
from iq_inverse import power,delay
from temporal_critic import CriticInverse
from twin_residual import Context,tokens,WIDTH,TWINS
from panel import FINGERPRINT_ARMS as ARMS

JOINT,SEQ,TIME,PA,FREQ,RESPONSE,TF=range(7)
LAYERS=((),(),(JOINT,),(SEQ,),(TIME,),(PA,),(FREQ,),(RESPONSE,),
        (JOINT,SEQ),(JOINT,SEQ,TIME),(JOINT,SEQ,PA),(JOINT,SEQ,TIME,PA))


def design(key):
    if key not in ARMS:
        raise ValueError("Unknown fingerprint supervision")
    return ARMS.index(key)


class Editor(nn.Module):
    """Zero-initialized, local complex direct/image/filter/innovation corrections."""
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(96,WIDTH),*[Context(d) for d in (1,2,4,8)],
                                  nn.LayerNorm(WIDTH),nn.Linear(WIDTH,10))
        nn.init.zeros_(self.encode[-1].weight)
        nn.init.zeros_(self.encode[-1].bias)

    def forward(self,y,anchor):
        rms=power(anchor).mean(1,True).clamp_min(1.e-8).sqrt()
        shift=torch.zeros_like(rms)
        raw,q=phase_tie(anchor,y,shift)
        aligned,p=phase_tie(anchor,delay(y,-24),1.-shift)
        innovation=torch.where(p>q,aligned,raw)-anchor
        prev=delay(anchor,1)
        following=delay(anchor,-1)
        waves=torch.stack((anchor,innovation,following-prev),1)/rms[:,None]
        weights=self.encode(tokens(waves)).transpose(1,2)
        weights=F.interpolate(weights,size=anchor.size(1),mode="linear",align_corners=False)
        coeff=torch.complex(weights[:,:5].tanh(),weights[:,5:].tanh())
        basis=torch.stack((anchor,anchor.conj(),.5*(following-prev),
                           .25*(following+prev-2*anchor),innovation),1)
        return anchor+.08*(coeff*basis).sum(1)


class Recovery(nn.Module):
    def __init__(self,n,parent=None):
        super().__init__()
        self.parent=CriticInverse("TC1",n) if parent is None else parent
        self.parent.eval().requires_grad_(False)
        self.editor=Editor()

    def source_omissions(self):
        return ["raw","full","anchor"]

    def forward(self,y,*,omit=""):
        base=self.parent(y)
        return base if omit=="anchor" else self.editor(y,base)


def relation(t):
    h=F.normalize(F.adaptive_avg_pool1d(t,8),dim=1,eps=1.e-6)
    return h.transpose(1,2)@h


class FrozenReadout:
    """Use the original native reader, including its own gain and normalization."""
    def __init__(self,side,reader):
        self.side=side
        self.ref=reader
        self.r=reader if side=="wisig" else reader.encoder
        self.net=self.r.core.id_backbone
        self.segments=1 if side=="wisig" else 6
        self.buffer={}
        def tap(name,pre=False):
            def hook(module,args,output):
                self.buffer[name]=args[0] if pre else output
            return hook
        self.handles=[mod.register_forward_hook(tap(k,pre)) for k,mod,pre in (
            ("input",self.net.fuse,True),("t2",self.net.t2,False),
            ("tf",self.net.cls_head.base_norm,False),("pa",self.net.cls_head.pa_norm,False),
            ("response",self.r.response_projection,False),("seq",self.r.sequence_pool,False))]

    def close(self):
        for h in self.handles:
            h.remove()
        self.buffer.clear()

    def __call__(self,data):
        self.buffer.clear()
        logits,joint=b.forward(self.ref,data,self.side)
        q=self.buffer
        raw=q["input"]
        time,freq,rho=raw.split((160,160,1),1)
        pa=self.net.cls_head.gain.tanh()*q["pa"]
        response=self.r.response_gain.tanh()*q["response"]
        combined=q["tf"]+pa+q["seq"]+response
        emb=torch.stack((combined,q["seq"],time,pa,freq,response,q["tf"]),1)
        features=emb.reshape(len(data),self.segments,7,160)
        rel=relation(q["t2"]).reshape(len(data),self.segments,8,8)
        self.buffer.clear()
        return logits,joint,features,rel,rho.reshape(len(data),self.segments,1)

    def substitute(self,left,right,k):
        a,b0=left[2],right[2]
        if k==TIME:
            data=torch.cat((b0[:,:,TIME],a[:,:,FREQ],left[4]),-1).reshape(-1,321)
            part=self.net.cls_head.base_norm(self.net.fuse(data)).reshape_as(a[:,:,TF])
            difference=part-a[:,:,TF]
        else:
            difference=b0[:,:,k]-a[:,:,k]
        return self.r.classify_features(left[1]+difference.mean(1))


def margin(logits,label):
    selected=logits.gather(1,label[:,None]).flatten()
    others=logits.masked_fill(F.one_hot(label,logits.size(1)).bool(),-torch.inf)
    return selected-others.amax(1)


@torch.no_grad()
def intervention(reader,clean,base):
    label=clean[0].argmax(1)
    first=margin(base[0],label)
    target=margin(clean[0],label)
    scores=[]
    for k in (SEQ,TIME,PA):
        fixed=(margin(reader.substitute(base,clean,k),label)-first).relu()
        broken=(target-margin(reader.substitute(clean,base,k),label)).relu()
        scores.append(.2+(fixed*broken).sqrt().clamp_max(4.))
    importance=torch.stack(scores,1)
    return importance/importance.mean(1,True)


def preservation(scores,teacher,raw,anchor):
    conf,lab=teacher.softmax(1).max(1)
    reliable=((conf-.5)/.4).clamp(0,1).detach()
    mt=margin(teacher,lab).clamp(0.,3.)
    mr=margin(raw,lab)
    ma=margin(anchor,lab)
    current=margin(scores,lab)
    good_r=mr>0
    good_a=ma>0
    floor=torch.minimum(torch.maximum(mr,ma).relu(),mt)
    protect=(floor-current-.05).relu()
    repair=(mt-current).relu()
    cost=torch.where(good_r|good_a,protect,repair)
    # Group-balanced counts protect rare cases when only one input was reliable.
    masks=torch.stack((good_r&good_a,good_r&~good_a,~good_r&good_a,~good_r&~good_a))
    grouped=(masks*(F.smooth_l1_loss(cost,torch.zeros_like(cost),reduction="none")*reliable)).sum(1)
    count=masks.sum(1)
    return (grouped/count.clamp_min(1)).sum()/(count>0).sum().clamp_min(1)


def feature_loss(idx,embeds,clean,relation_target,teacher,raw,anchor,weights):
    logits,h,features,r,_=embeds
    conf=teacher.softmax(1).amax(1)
    if idx==1:
        costs=F.kl_div(logits.log_softmax(1),teacher.softmax(1),reduction="none").sum(1)
        return (costs*conf).mean()
    layers=LAYERS[min(idx,11)]
    costs=[]
    for k in layers:
        if k==JOINT:
            d=1-F.cosine_similarity(h,clean[:,:,JOINT].mean(1))
        else:
            d=1-F.cosine_similarity(features[:,:,k],clean[:,:,k],dim=2).mean(1)
        if idx==13 and k!=JOINT:
            d=d*weights[:,k-1]
        costs.append(d)
    result=torch.stack(costs).mean(0).mean()
    if idx>=12:
        result=result+.05*preservation(logits,teacher,raw,anchor)
    if idx==14:
        result=result+.25*(r-relation_target).square().mean()
    if idx==15:
        result=result+.25*(1-F.cosine_similarity(h[:TWINS],h[TWINS:2*TWINS])).mean()
    return result


def physical(z,anchor,target):
    scale=power(anchor).mean(1).clamp_min(1.e-7)
    ref=power(anchor-target).mean(1)
    err=power(z-target).mean(1)
    return ((err-ref)/(ref+.01*scale)+.5*power(z-anchor).mean(1)/scale).mean()
