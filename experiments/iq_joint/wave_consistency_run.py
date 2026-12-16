"""Stagewise measurement consistency, fixed source teacher, no parent G."""
import sys
import torch
from torch.nn import functional as F
import bindings as b
import cycle_posterior_run as base
from fit import policy, guide, load
from iq_inverse import delay, power, gradient
from measure_run import predict_native
from observable_run import directed
from wave_consistency import WaveConsistency, propagate, coherent, ARMS

RUN="20261217-phase1-iq-wave-consistency-wisig-lora-m8-r61"


def contract(side,key,src):
    return dict(base.contract(side,key,src),rank=1,algorithm="wave_consistency")


def aligned(t,shift):
    return torch.where(shift[:,None].bool(),delay(t,-24),t)


def losses(net,ref,project,cache,side,batch,strength):
    ids,x,y,s,offset,trace=batch
    z,start,logits,predicted,op,stages=net(y,aux=True)
    idx=torch.tensor(ids.tolist(),device=y.device,dtype=torch.long)
    ground,teacher,h0=(v.index_select(0,idx) for v in cache)
    confidence,label=teacher.softmax(1).max(1)
    keep=confidence>=.95
    same=trace[...,12].sum(1)==0
    timing=torch.where(same,0,1+offset)
    goal=torch.where(offset[:,None].bool(),x,s)
    target=aligned(s,offset)
    err=z-goal
    actual=trace[...,11:13].transpose(1,2).clamp_min(1.e-6).log()
    estimate=F.avg_pool1d(predicted,64,64)
    profile=F.smooth_l1_loss(estimate/6.,actual/6.,beta=.1)
    # Compare exact received signal to the predicted image of the clean coordinate.
    action=power(propagate(goal,op)-target).mean()
    fidelity=power(propagate(z,op)-target).mean()
    mse=power(err).mean()
    k=len(x)//2
    pair=power(err[:k]-err[k:]).mean(1)
    between=power(goal[:k]-goal[k:]).mean(1)
    value=(mse+.12*power(gradient(err)).mean()+.18*power(stages[0]-goal).mean()+
           .5*power(start-target).mean()+.12*(pair/between.clamp_min(.01)).mean()+
           .25*F.cross_entropy(logits,timing)+.15*profile+.25*action+.10*fidelity+
           2.*(same*power(z-x).mean(1)).mean())
    if net.detail:
        a=z-coherent(z,net.p)
        d=goal-coherent(goal,net.p)
        value=value+.08*(power(a-d).mean(1)/(power(d).mean(1)+.01)).mean()
    if strength:
        feats=project(z)
        p,h=b.forward(ref,feats,side)
        identity=.26*guide(p,h,teacher,h0)+.08*(F.cross_entropy(
            p,label,reduction="none")*keep).mean()+.1*F.smooth_l1_loss(feats,ground)
        value=value+strength*(identity+.16*directed(h,h0,confidence,trace))
    return value,keep,torch.stack((mse.detach(),action.detach(),(logits.argmax(1)==timing).float().mean()))


def run(stage,side,key=None):
    if stage=="smoke":
        key="WC3"
    if side not in b.SIDES or key not in ARMS:
        raise ValueError("Unknown reconstruction")
    out=b.RUNS/RUN/side/key
    if stage in ("smoke","train"):
        base.train(side,key,out,stage=="smoke",builder=WaveConsistency,lossfn=losses,describe=contract)
    elif stage=="predict":
        meta=b.read(out/"frozen.json")
        if any(k not in meta or meta[k]!=v for k,v in contract(side,key,b.source_parent(side)).items()):
            raise ValueError("Wrong frozen source")
        net=load(out/"final.pt",WaveConsistency(key,b.N[side])).eval().requires_grad_(False).cuda()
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
