"""Jointly restore phase and fine-scale clean variation with a frozen, side-specific reader."""
import sys
import torch
from torch.nn import functional as F
import bindings as b
import cycle_posterior_run as base
from cycle_posterior import targets
from fit import policy,guide,load
from iq_inverse import delay,power,gradient
from measure_run import predict_native
from observable_run import directed
from coherent_modes import CoherentModes,ARMS

RUN="20261217-phase1-iq-coherent-modes-wisig-lora-m8-r62"


def contract(side,key,src):
    return dict(base.contract(side,key,src),algorithm="coherent_modes")


def geometry(h,h0,confidence):
    # Match structure across different packets without treating every other TX as a negative.
    feature=F.normalize(h,dim=1)
    reference=F.normalize(h0.detach(),dim=1)
    weight=confidence[:,None]*confidence[None,:]
    gram=feature@feature.T
    clean=reference@reference.T
    k=len(h)//2
    w=confidence[:k]*confidence[k:]
    relative=F.smooth_l1_loss(gram[:k,k:].diagonal(),clean[:k,k:].diagonal(),beta=.08,reduction="none")
    return (weight*F.smooth_l1_loss(gram,clean,beta=.08,reduction="none")).mean()+(relative*w).mean()


def losses(net,ref,project,cache,side,batch,strength):
    ids,x,y,signal,offset,trace=batch
    z,rx,logits,state=net(y,aux=True)
    idx=torch.tensor(ids.tolist(),device=y.device,dtype=torch.long)
    features0,teacher,h0=(v.index_select(0,idx) for v in cache)
    same=trace[...,12].sum(1)==0
    timing=torch.where(same,0,1+offset)
    target=torch.where(offset[:,None].bool(),delay(signal,-24),signal)
    free=base.phase_match(x,z)
    goal=torch.where(offset[:,None].bool(),x,free) if net.anchor else free
    err=z-goal
    mse=power(err).mean()
    k=len(x)//2
    aligned=z*(x*goal.conj()).mean(1,True)
    pair=power((aligned[:k]-aligned[k:])-(x[:k]-x[k:])).mean(1)
    apart=power(x[:k]-x[k:]).mean(1).clamp_min(.05)
    noise=F.smooth_l1_loss(state,targets(trace),beta=.15)
    value=mse+.18*power(gradient(err)).mean()+.08*(pair/apart).clamp_max(4.).mean()
    value=value+.45*power(rx-target).mean()+2.*(same*power(z-x).mean(1)).mean()
    value=value+.20*F.cross_entropy(logits,timing)+.18*noise
    if net.modes:
        residual=net.whiten(z-free)
        value=value+.12*F.smooth_l1_loss(torch.view_as_real(residual),
                                         torch.zeros_like(torch.view_as_real(residual)),beta=.3)
    confidence,label=teacher.softmax(1).max(1)
    accepted=confidence>=.95
    if strength:
        features=project(z)
        pred,h=b.forward(ref,features,side)
        identity=.23*guide(pred,h,teacher,h0)+.08*(F.cross_entropy(
            pred,label,reduction="none")*accepted).mean()
        identity=identity+.08*F.smooth_l1_loss(features,features0)+.12*directed(h,h0,confidence,trace)
        if net.key=="CM3":
            identity=identity+.3*geometry(h,h0,confidence)
        value=value+strength*identity
    return value,accepted,torch.stack((mse.detach(),noise.detach(),(logits.argmax(1)==timing).float().mean()))


def run(stage,side,key=None):
    if stage=="smoke":
        key="CM3"
    if side not in b.SIDES or key not in ARMS:
        raise ValueError("Unknown mode comparison")
    out=b.RUNS/RUN/side/key
    if stage in ("smoke","train"):
        base.train(side,key,out,stage=="smoke",builder=CoherentModes,lossfn=losses,describe=contract)
    elif stage=="predict":
        meta=b.read(out/"frozen.json")
        if any(k not in meta or meta[k]!=v for k,v in contract(side,key,b.source_parent(side)).items()):
            raise ValueError("Wrong source or reader")
        net=load(out/"final.pt",CoherentModes(key,b.N[side])).eval().requires_grad_(False).cuda()
        predict_native(side,key,out,net)
    elif stage=="score" and side=="wisig":
        from score import score
        score(out,side,key)
    else:
        raise ValueError("Unsupported phase or truth side")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
