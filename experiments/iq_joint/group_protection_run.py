"""Protect per-class clean decisions with direct utility of measured IQ actions."""
import sys
import time
from functools import partial
import torch
from torch.nn import functional as F
import bindings as b
import joint_response as m
import joint_response_run as old
from panel import GROUP_PROTECTION_ARMS as ARMS
from replay_correction_run import fixed_energy
from frozen_guide_run import FrozenStudy
from sample_field_run import paired_order
from motion_field_run import predict_group
from fit import policy,export
from predict import decide
from risk_field_run import clip_folds
from joint_response_run import STEPS,EPOCHS,SEED

RUN="20261218-phase1-iq-group-protection-wisig-lora-m64-r122"
RULES=("time","matched_frequency","matched_both","joint","relative",
       "consistent","time_control","agreement")
FREQUENCY=[m.GRID.index((g,0.,t)) if t else 0 for g,t,f in m.GRID]
BOTH=[m.GRID.index((g,t,t)) if t else 0 for g,t,f in m.GRID]
FIELDS=(*old.FIELDS,"policy_value","shortfall")


def first(key):
    return ARMS[ARMS.index(key)//8*8]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+8]


def config(key):
    g,j=divmod(ARMS.index(key),8)
    return dict(branches=7,noise=g>=2,grouped=bool(g%2),rule=RULES[j])


def metadata(side,key):
    spec=old.metadata(side,old.ARMS[0])
    return dict(spec,stage=key,origin=first(key),shared_prediction=first(key),
                updates=old.STEPS if key==first(key) else 0,
                class_source="same-side frozen clean decision",**config(key))


def offset(scores,ref):
    # Both predictors express expected change with respect to the *same* SIR1.
    base,rel=scores.unbind(-1)
    base=base.clone()
    base[:,:,0]=0.
    idx=ref[None,:,None].expand(len(base),-1,1)
    return base-base.gather(2,idx),rel.scatter(2,idx,0.)


def projected(scores,ref,rule):
    if rule in ("time","joint","relative"):
        return m.decision(rule,scores,ref)
    if rule not in ("consistent","time_control","agreement"):
        raise ValueError("Unknown control rule")
    a,both=offset(scores,ref)
    q=.5*(a+both)
    def lower(v):
        return v.mean(0)-v.std(0,unbiased=False)
    utility=torch.minimum(lower(a),lower(both)) if rule=="agreement" else lower(q)
    if rule=="time_control":
        utility=utility.masked_fill(utility.new_tensor(m.GRID)[None,:,2]!=0,-torch.inf)
    best,idx=utility.max(1)
    return F.one_hot(torch.where(best>0,idx,ref),m.N).to(utility)


def risk(scores,ref,obs,rx,classes,grouped):
    x,y=offset(scores,ref)
    prob=(12.*(x+y)).softmax(2)
    hit=obs[:,:,0]
    advantage=hit-hit.gather(1,ref[:,None])
    outcome=(prob*advantage[None]).sum(2)
    allowed=(torch.arange(m.FOLDS,device=rx.device)[:,None]!=rx[None]).to(prob)
    count=allowed.sum(1).clamp_min(1.)
    gains=outcome*allowed
    # Sum within each pseudo-class first, so one class cannot pay off another's loss.
    grouped_gains=gains@classes if grouped else gains.sum(1,True)
    return gains.sum(1)/count,(-grouped_gains).relu().sum(1)/count


def objective(outputs,obs,stable,ref,rx,classes,cfg):
    core,stats=m.objective(outputs,obs,stable,ref,rx,cfg)
    logits=outputs[0]
    scores=torch.stack((m.local.nd.expected(logits)[0],
                        m.local.nd.expected(logits[...,2:])[0]),-1)
    value,cost=risk(scores,ref,obs,rx,classes,cfg["grouped"])
    loss=core+4.*(cost-value).sum()
    stats[0]=loss.detach()/m.FOLDS
    return loss,torch.cat((stats,torch.stack((value.mean(),cost.mean())).detach()))


def choose(key,z,options,scores):
    atoms,weights,ref=options
    rule=config(key)["rule"]
    if rule in ("matched_frequency","matched_both"):
        row=torch.arange(len(z),device=z.device)
        idx=projected(scores,ref,"time").argmax(1)
        axis=FREQUENCY if rule=="matched_frequency" else BOTH
        candidate=weights[row,idx.new_tensor(axis)[idx]]
        w=fixed_energy(weights[row,idx],candidate,atoms)
    else:
        w=(projected(scores,ref,rule)[:,:,None]*weights).sum(1)
    return z+(w[:,:,None]*atoms).sum(1),w


class Recovery(m.Recovery):
    def __init__(self,key,n):
        super().__init__(m.ARMS[0],n)
        first(key)
        self.key=key

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]


def assemble(side,key):
    model=old.assemble(side,old.ARMS[0])
    new=Recovery(key,b.N[side])
    new.parent=model.parent
    new.natural=model.natural
    new.hard=model.hard
    return new.eval().requires_grad_(False)


@torch.no_grad()
def grouping(side,info,reader,exact):
    # Read the same 600 source clean packets as the measured bank. No target,
    # V, U identities or previously fitted decision heads are opened here.
    source=b.source_parent(side)
    bank=old.upstream.pool.training_bank(side,source)
    ids,rev=info[:,0].unique(sorted=True,return_inverse=True)
    if len(ids)!=600 or ids.min()<b.ROLES[side][0] or ids.max()>=len(bank):
        raise ValueError("Invalid training-source IDs")
    labels=[]
    for block in ids.split(10 if side=='lora' else 30):
        clean=b.tensor(bank[block.numpy(),0])
        labels.append(decide(reader,exact(clean),side).cpu().long())
    labels=torch.cat(labels)
    members=F.one_hot(labels,b.CLASSES[side]).float()
    return members[rev],members.sum(0).long().tolist()


def inputs(side):
    data,counts=old.bank(side)
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    members,groups=grouping(side,data[2],ref,exact)
    guard.end_reader(ref)
    counts["clean_groups"]=groups
    return [*data,members],counts


evaluate=partial(old.native.fixed.evaluate,selector=choose)


def smoke(side):
    key=ARMS[24]
    data,counts=inputs(side)
    model=assemble(side,key).cuda()
    model.head.requires_grad_(True)
    ix=paired_order(data[2],torch.Generator().manual_seed(old.SEED))[0]
    x,obs,info,stable,ctrl,classes=[t[ix].cuda() for t in data]
    opt=torch.optim.AdamW(model.head.parameters(),lr=.0005,fused=True)
    loss,stats=objective(model.head(x),obs,stable,ctrl,info[:,1],classes,config(key))
    loss.backward()
    clip_folds(model.head)
    opt.step()
    model.eval().requires_grad_(False)
    print("UPDATE",side,counts["clean_groups"],stats.tolist(),flush=True)
    _,y,_,ids,_=next(old.upstream.pool.source_batches(side,0,sampler=old.fresh,draw=old.DRAW))
    if not torch.equal(data[2][:len(y)],ids.cpu()):
        raise ValueError("Mismatched source packets")
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    with torch.inference_mode():
        parts=model.proposals(y)
        base=choose(key,*parts)[0]-parts[0]
        for i,k in enumerate(group(key)):
            model.key=k
            chosen=choose(k,*parts)[0]
            if i in (1,2):
                torch.testing.assert_close((chosen-parts[0]).norm(dim=1),base.norm(dim=1),
                                           rtol=.001,atol=.0001)
            torch.testing.assert_close(model(y[:1]),chosen[:1],rtol=.001,atol=.001)
    # The frozen sinc filter tracks tensor versions even in evaluation mode.
    values,_=evaluate(model,group(key),y,ref,exact,side)
    if len(values)!=8 or any(q.shape!=(len(y),3) for q in values):
        raise ValueError("Incomplete policy outputs")
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)


def fit(side,key):
    data,counts=inputs(side)
    torch.manual_seed(SEED)
    gen=torch.Generator().manual_seed(SEED)
    net=m.Surface().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00001)
    start=time.monotonic()
    hist=[]
    step=0
    for _ in range(EPOCHS):
        total=0.
        for ix in paired_order(data[2],gen):
            x,obs,info,stable,ctrl,classes=[t[ix].cuda() for t in data]
            opt.zero_grad(set_to_none=True)
            loss,stats=objective(net(x),obs,stable,ctrl,info[:,1],classes,config(key))
            if not stats.isfinite().all():
                raise FloatingPointError("Nonfinite joint loss")
            loss.backward()
            clip_folds(net)
            opt.step()
            sched.step()
            total+=stats
            step+=1
            if step in (1,10) or step%200==0:
                print("FIT",side,key,step,stats.tolist(),round(time.monotonic()-start,2),flush=True)
        hist.append((total/150).tolist())
    if step!=STEPS:
        raise ValueError("Incomplete joint fitting")
    secs=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    model=assemble(side,key)
    model.head=net.cpu()
    for k in group(key):
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,k),history=hist,fields=FIELDS,
           params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in net.parameters()),
           peak_MiB=peak if k==key else 0,seconds=secs if k==key else 0.))
        print("FROZEN",side,k,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Invalid side")
    if stage=="smoke":
        return smoke(side)
    lead=first(key)
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if lead!=key:
        raise ValueError("Only the group lead may fit or predict")
    if stage=="train":
        fit(side,key)
    elif stage=="predict":
        predict_group(side,group(key),b.RUNS/RUN/side,metadata,group(key),Recovery,
                      evaluator=evaluate,summarize=old.native.stats,
                      held_evaluator=partial(old.native.fixed.old.held_group,selector=choose))
    else:
        raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
