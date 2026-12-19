"""Train the waveform heads directly through the same-side frozen PAMF."""
import sys
import time
from functools import partial
import torch
from torch.nn import functional as F
import bindings as b
import fingerprint_experts as m
import detail_residual_run as prev
import numpy as np
import edit_risk_run as risk
from edit_risk_run import source
from fingerprint_experts import ARMS,Recovery,choose,config,first,group,N
from fingerprint_preserve import FrozenReadout,margin,SEQ,PA
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from native_detail_run import evaluate as dense
from common_repair_run import held_group
from fit import export,policy

RUN="20261219-phase1-iq-fingerprint-experts-wisig-lora-m32-r134"
evaluate=partial(risk.evaluate,selector=m.select,actions=N)
stats=partial(risk.stats,actions=N)
SEED=2026123241
EPOCHS=5
STEPS=2280
FIELDS=("loss","physical","joint","specialist","protect","margin_gain","same_channel",
        "noise","rank","availability","edit_rms","fixable","vulnerable","gradient")


def metadata(side,key):
    base=prev.metadata(side,"LDR0")
    return dict(base,stage=key,origin=first(key),shared_prediction=first(key),
                seed=SEED,epochs=EPOCHS,steps=STEPS,batch=50,
                updates=STEPS if key==first(key) else 0,bank=base["bank"],
                guide=True,simulation=config(key)["paired"],candidates=N+1,
                strength=None,**config(key))


def assemble(side,key):
    model=Recovery(key,b.N[side])
    model.parent=prev.pair.assemble(side,"BCL24")
    return model


def event_labels(anchor,candidates,label):
    correct=anchor.argmax(1)==label
    hits=candidates.argmax(2)==label[:,None]
    return ((~correct)&hits.any(1)).long()+2*(correct&~hits.all(1)).long()


def selection_loss(scores,event,utility):
    # Normalize only within this packet. Candidate 0 has exact utility zero.
    target=utility.detach()
    target=target/(target.abs().amax(1,True)+.025)
    rank=scores[:,:3].tanh()
    absolute=F.smooth_l1_loss(rank,target)
    def pairs(z):
        return z[:,:,None]-z[:,None,:]
    relative=F.smooth_l1_loss(pairs(rank),pairs(target))
    hazard=F.cross_entropy(scores[:,3:],event,weight=scores.new_tensor([1.,16.,16.]))
    return absolute+relative,hazard


def same_channel(base,edited,clean):
    # Keep the shared correction pointed at clean, and damp the change induced by the noise draw.
    def parts(t):
        x,y=t.chunk(2)
        return (x+y)*.5,(x-y)*.5
    def norm(t):
        return t.square().sum(-1).mean((-1,-2))
    b0,b1=parts(base)
    z0,z1=parts(edited)
    target=parts(clean)[0]
    start=norm(b0-target)
    drift=norm(b1)
    shared=(norm(z0-target)-start)/(start+.02)
    varying=(norm(z1)-drift)/(drift+.02)
    return .5*(shared+varying).mean()


def objective(key,net,reader,project,data,paired):
    y,a,c,target,ratio,teacher,clean_h,features,_,primary,_=data
    cfg=config(key)
    batch=len(y)
    edits,scores,noise=net(y,a,c)
    z=a[:,None]+edits
    # Compare changes on the same differentiable DSP. Exact clean references remain detached.
    with torch.no_grad():
        anchor,h0,base,*_=reader(project(a))
        ref=F.normalize(features[:,:,[0,2]],dim=-1)[:,None]
        origin=F.normalize(base[:,:,[SEQ,PA]],dim=-1)[:,None]
    logits,h,layers,*_=reader(project(z.flatten(0,1)))
    logits=logits.reshape(batch,N,-1)
    h=h.reshape(batch,N,-1)
    moved=F.normalize(layers[:,:,[SEQ,PA]],dim=-1).reshape(batch,N,-1,2,160)
    base_error=(origin-ref).square().sum(-1).mean(2)
    edited_error=(moved-ref).square().sum(-1).mean(2)
    layer=(edited_error-base_error)/(base_error+.03)
    specialist=torch.stack((layer[:,0,0],layer[:,1,1],layer[:,2].mean(1)),1)
    joint0=1.-F.cosine_similarity(h0,clean_h,dim=1)[:,None]
    joint1=1.-F.cosine_similarity(h,clean_h[:,None],dim=2)
    joint=(joint1-joint0)/(.015+joint0)
    label=teacher.argmax(1)
    prior=margin(anchor,label)[:,None]
    now=margin(logits.flatten(0,1),label.repeat_interleave(N)).reshape(batch,N)
    # Reward improvement close to the decision boundary, penalize erosion on correct packets.
    change=now-prior
    reliable=(anchor.argmax(1)==primary.argmax(1)).float()[:,None]
    trust=(.1+.9*teacher.softmax(1).amax(1))[:,None]*reliable
    protect=(prior>=0)*(-change-.01).relu()/(1.+prior.abs())
    gain=change.tanh()*torch.exp(-prior.relu()/2.)
    scale=m.rms(a)
    initial=((a-target)/scale).abs().square().mean(1,True)
    final=((z-target[:,None])/scale[:,None]).abs().square().mean(2)
    physical=((final-initial)/(initial+.01)).relu()
    size=(edits/scale[:,None]).abs().square().mean(2)
    identity=trust*(.4*protect-.15*gain)
    regular=.15*physical+6.*size
    # Hold the total feature-loss weight constant when specializing the heads.
    feature=.5*(joint+specialist) if cfg["specialize"] else joint
    restore=(feature+identity+regular).mean()
    twins=same_channel(origin,moved,ref) if paired and cfg["paired"] else restore.new_zeros(())
    noise_loss=F.smooth_l1_loss(noise,ratio) if cfg["paired"] else restore.new_zeros(())
    event=event_labels(anchor,logits,label)
    utility=trust*(gain-2.*protect)+.5*((logits.argmax(2)==label[:,None]).float()-
                                      (anchor.argmax(1)==label).float()[:,None])-.3*feature
    rank,availability=selection_loss(scores,event,utility)
    policy_loss=rank+.25*availability
    loss=restore+.25*twins+.05*noise_loss+policy_loss
    stats=torch.stack((loss,physical.mean(),joint.mean(),specialist.mean(),protect.mean(),
                       gain.mean(),twins,noise_loss,rank,availability,size.sqrt().mean(),
                       (event==1).float().mean(),(event==2).float().mean()))
    return loss,stats.detach()


def accumulate(key,net,reader,project,items,paired):
    # A matched pair must stay in the same microbatch. Keep peak E112 memory bounded.
    n=len(items[0])
    rows=torch.arange(n,device=items[0].device)
    if paired:
        halves=rows.reshape(2,-1)
        groups=[pair.flatten() for pair in halves.split(13,dim=1)]
    else:
        groups=rows.split(26)
    total=items[0].real.new_zeros(len(FIELDS)-1)
    for ix in groups:
        data=[q[ix] for q in items]
        loss,stats=objective(key,net,reader,project,data,paired)
        weight=len(ix)/n
        (loss*weight).backward()
        total+=weight*stats
    return total


def smoke(side):
    key=ARMS[12]
    model=assemble(side,key).eval().cuda()
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    info,data=source(side,0)
    left,right,_=prev.twins(info)
    ix=torch.cat((left[:25],right[:25]))
    items=[v[ix].cuda() for v in data]
    y=items[0]
    with torch.no_grad():
        a,b0=m.render_pair(*model.parent.proposals(y[:12]))
        for v,test in ((a,items[1]),(b0,items[2])):
            torch.testing.assert_close(v,test[:12],atol=.001,rtol=.001)
        before=reader(project(a))[0]
        matched=int((before.argmax(1)==items[9][:12].argmax(1)).sum())
    record=accumulate(key,model.editor,reader,project,items,True)
    norms=[float(torch.nn.utils.clip_grad_norm_(module.parameters(),1.,error_if_nonfinite=True))
           for module in (model.editor.temporal,model.editor.nonlinear,model.editor.decision)]
    if not min(norms)>0 or not record.isfinite().all() or any(p.grad is not None for p in model.parent.parameters()):
        raise ValueError("Invalid specialist gradients or parent update")
    torch.optim.AdamW(model.editor.parameters(),lr=.0003).step()
    reader.close()
    with torch.inference_mode():
        parts=model.proposals(y[:12])
        for k in group(key):
            model.key=k
            torch.testing.assert_close(model(y[:1]),choose(k,*parts)[0][:1],atol=.001,rtol=.001)
    with torch.no_grad():
        results,_=evaluate(model,group(key),y[:12],ref,exact,side)
        original,_=dense(model,group(key),y[:12],ref,exact,side,selector=choose)
        for actual,expected in zip(results,original,strict=True):
            np.testing.assert_allclose(actual,expected,rtol=.00001,atol=.00001)
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,"base projection",matched,12,
          "gradients",norms,"peak",torch.cuda.max_memory_allocated()//2**20,flush=True)


def fit(side,key):
    start=time.monotonic()
    parts,counts=prev.bank(side)
    torch.manual_seed(SEED)
    model=assemble(side,key)
    net=model.editor.train().cuda()
    ref,_,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    policy_params=list(net.decision.parameters())
    core=[v for name,v in net.named_parameters() if not name.startswith("decision.")]
    opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
    gen=torch.Generator().manual_seed(SEED)
    history=[]
    step=0
    for _ in range(EPOCHS):
        totals=torch.zeros(len(FIELDS),device="cuda")
        for i in torch.randperm(prev.SHARDS,generator=gen).tolist():
            values,triples=parts[i]
            for idx,paired in prev.batches(triples,gen):
                items=[v[idx].cuda() for v in values]
                opt.zero_grad(set_to_none=True)
                stats0=accumulate(key,net,reader,project,items,paired)
                norm=torch.nn.utils.clip_grad_norm_(core,1.,error_if_nonfinite=True)
                torch.nn.utils.clip_grad_norm_(policy_params,1.,error_if_nonfinite=True)
                if not stats0.isfinite().all():
                    raise FloatingPointError("Invalid restoration loss")
                opt.step()
                sched.step()
                totals+=torch.cat((stats0,norm.reshape(1)))
                step+=1
                if step in (1,10) or step%228==0:
                    print("FIT",side,key,step,stats0.tolist(),round(time.monotonic()-start,2),flush=True)
        history.append((totals/(57*prev.SHARDS)).tolist())
    reader.close()
    guard.end_reader(ref)
    if step!=STEPS:
        raise ValueError("Incomplete training")
    peak=torch.cuda.max_memory_allocated()//2**20
    net.cpu().eval()
    seconds=time.monotonic()-start
    for k in group(key):
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,k),history=history,fields=FIELDS,
               params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in net.parameters()),
               seconds=seconds,peak_MiB=peak))
        print("FROZEN",side,k,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Invalid dataset")
    if stage=="smoke":
        return smoke(side)
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if key!=first(key):
        raise ValueError("Group leader only")
    if stage=="train":
        return fit(side,key)
    if stage=="predict":
        return predict_group(side,group(key),b.RUNS/RUN/side,metadata,group(key),Recovery,
                  evaluator=evaluate,summarize=stats,
                  held_evaluator=partial(held_group,selector=choose,anchor_name="PDV4"))
    raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
