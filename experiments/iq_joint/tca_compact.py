"""One 853329-parameter student; experiment rows vary training, not inference."""
import torch
from torch.nn import functional as F
from panel import TCA_COMPACT_ARMS as KEYS
from sfx5_observation import Observer,trainable,coarse
from sfx5_mobile import phase_fit,rms
from fingerprint_preserve import margin
from bindings import forward

# Scope of updates, clean margin, logit KD, representation KD, consistency, IQ.
SETTINGS = (
    ("decoder",.045,0.,0.,0.,1.),
    ("decoder",.12,.04,.03,.02,1.),
    ("decoder",.3,.06,.06,.05,.5),
    ("decoder",.6,.12,.06,.08,.25),
    ("context",.06,.08,.04,0.,1.),
    ("context",.15,.05,.05,.05,.65),
    ("context",.35,.10,.08,.06,.40),
    ("context",.75,.12,.06,.08,.20),
    ("path",.08,.04,.02,.02,1.),
    ("path",.20,.04,.04,.06,.60),
    ("path",.45,.06,.06,.10,.35),
    ("path",.85,.12,.08,.15,.15),
)
CONFIG = dict(zip(KEYS,SETTINGS,strict=True))
NAMES = ("total","wave","tc1","edit","hidden","coarse","margin","response","feature","pair","grad")


def student(base=None):
    return Observer("OMD2",base)


def parameters(net,key):
    early,late,aux = trainable(net,True)
    scope = CONFIG[key][0]
    if scope!="decoder":
        extra = [net.base.context.kernel.local,net.base.context.kernel.encode]
        if scope=="path":
            extra += [net.base.context.spectral,net.base.path,net.base.repeat]
        for part in extra:
            early.extend(part.requires_grad_(True).parameters())
    return early,late,aux


def logits_kd(s,t,tau=2.):
    return F.kl_div((s/tau).log_softmax(1),(t/tau).softmax(1),reduction="none").sum(1)*tau*tau


def loss(net,key,aux,batch,reader,transform,side,frozen_kernel):
    _,wm,wl,wf,wp,ws = CONFIG[key]
    y = batch["y"]
    buf = {}
    def hint(m,args,out):
        buf["input"] = out.detach()
    def up(m,args,out):
        buf["student"] = out
    kernel = net.base.context.kernel
    hooks = [kernel.encode.register_forward_hook(hint),kernel.up.register_forward_hook(up)]
    try:
        output,z,edits,h = net.details(y)
    finally:
        for hook in hooks:
            hook.remove()
    with torch.no_grad():
        ref = coarse(frozen_kernel,buf["input"])
    transfer = ((buf["student"]-ref).square().mean((1,2))/(ref.square().mean((1,2))+.001)).mean()
    scale = rms(batch["final"])
    def error(x,t):
        return ((x-phase_fit(t,x))/scale).abs().square().mean(1)
    wave = error(output,batch["final"])
    # The four clean controls retain a separate amplitude constraint.
    waveform = wave.mean()+.35*wave[-4:].mean()
    tc = error(z,batch["z"]).mean()
    delta = batch["edits"]
    orient = (z.detach()*batch["z"].conj()).mean(-1,True)
    delta = delta*(orient/orient.abs().clamp_min(1.e-8))[:,None]
    edit = ((edits[:,:2]-delta).abs().square().mean((1,2)) /
            (delta.abs().square().mean((1,2))+(.008*scale.flatten()).square())).mean()
    latent = aux(h.reshape(len(h),16,-1,64).mean(2))
    hint_loss = F.smooth_l1_loss(latent,batch["features"])
    score,feat = forward(reader,transform(output),side)
    clean = batch["clean_scores"]
    target = batch["teacher_scores"]
    confidence,label = clean.softmax(1).max(1)
    old = margin(target,label)
    a,b = (old[:48]>0).chunk(2)
    weight = confidence*(1+F.pad((a!=b).float().repeat(2),(0,4)))
    now = margin(score,label)
    risk = (weight*F.softplus(-now)).mean()+.75*(confidence*(old>0)*F.relu(old.clamp(0,2)-now-.03)).mean()
    # The teacher response is useful on its own confident matches. The clean
    # packet supplies soft targets when its noisy views disagree with it.
    mix = (.7*(old>0).float()+.1)*confidence
    response = (mix*logits_kd(score,target)+(1-mix)*logits_kd(score,clean)).mean()
    feature = (1-F.cosine_similarity(feat.flatten(1),batch["teacher_feature"],dim=1)).mean()
    first,second = score[:48].chunk(2)
    pair = .5*(logits_kd(first,second.detach())+logits_kd(second,first.detach())).mean()
    total = (ws*(waveform+.35*tc+.012*edit+.05*hint_loss+.01*transfer)
             +wm*risk+wl*response+wf*feature+wp*pair)
    return total,torch.stack((total,waveform,tc,edit,hint_loss,transfer,risk,response,feature,pair)).detach()
