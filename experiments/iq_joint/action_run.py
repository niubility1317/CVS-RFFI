"""N5 branch actions, privileged regression and optional matched PAMF updates."""
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import joint_n5_run as joint
import efficient_run as clean
from action_n5 import ActionN5, ARMS, SUPERVISED, PROTECTED, action_target, protect
from fit import policy, load, export, guide, fine_reader
from iq_inverse import power
from many import LONG_STEPS, Many
from measure_run import predict_native
from measurement import physical_loss
from observable_run import TwoVisits, WISIG_PARENT, STEPS
from panel import ACTION_TUNED, ACTION_CONTROLS

TUNED=ACTION_TUNED+ACTION_CONTROLS
FEEDBACK=("AF7","AF9")
from path_n5_run import load_trace
from refine_run import training_bank

RUN="20261216-phase1-iq-action-n5-wisig-lora-m16-r39"
SEED=2026121681


def student_loss(arm,student,features,side,ground,teacher,h0,ids,labels,nL,*,alignment=None,trace=None):
    if arm not in TUNED:
        raise ValueError("Student not registered")
    L,U,truth=joint.labelled(ids,labels,nL,features.device)
    current=features if arm in FEEDBACK else features.detach()
    scores,emb=b.forward(student,torch.cat((ground,current)),side)
    c,p=scores.chunk(2)
    confidence,targets=teacher.softmax(1).max(1)
    ce=F.cross_entropy(c[L],truth,label_smoothing=.01)+.68*F.cross_entropy(p[L],truth,label_smoothing=.01)
    ssl=(F.cross_entropy(p[U],targets[U],reduction="none")*(confidence[U]>=.95)).mean()
    result=.10*(ce+ssl+1.5*guide(c,emb[:len(features)],teacher,h0))
    if alignment is not None:
        result=result+alignment(emb[len(features):],h0,confidence,trace)
    return result


def objective(g,arm,ref,project,side,batch,cache,student=None,labels=None,nL=None,*,alignment=None,objectives=None):
    ids,x,y,signal,offset,trace=batch
    idx=torch.tensor(ids.tolist(),device=y.device,dtype=torch.long)
    ground,teacher,h0=(v.index_select(0,idx) for v in cache)
    confidence,label=teacher.softmax(1).max(1)
    keep=confidence>=.95
    z,s,timing,state=g.training_parts(y)
    features=project(z)
    pred,h=b.forward(ref,features,side)
    identity=.26*guide(pred,h,teacher,h0)+.08*(F.cross_entropy(
        pred,label,reduction="none")*keep).mean()+.10*F.smooth_l1_loss(features,ground)
    if arm=="AF0" and alignment is not None:
        identity=identity+alignment(h,h0,confidence,trace)
    if objectives is not None:
        identity=objectives(ref,project,side,batch,teacher,pred,z,identity)
    loss=physical_loss(z,s,timing,y,x,signal,offset)+identity
    if hasattr(g,"simulation_loss"):
        loss=loss+g.simulation_loss(state,z,x,signal,offset,trace,received=y)
    if arm in SUPERVISED:
        gains,base,basis=state
        opt=action_target(base,basis,x,signal,offset,trace,g.path.cap)
        if arm in PROTECTED:
            grad=torch.autograd.grad(identity,gains,retain_graph=True)[0]
            opt=protect(gains,opt,grad,g.path.cap)
        loss=loss+.20*F.mse_loss(gains,opt)
    if arm in TUNED:
        loss=loss+student_loss(arm,student,features,side,ground,teacher,h0,ids,labels,nL,
                               alignment=alignment,trace=trace)
    return loss,keep


def train(side,arm,folder,*,smoke=False,seed=SEED,row=None,study=None):
    row=row or arm
    torch.manual_seed(seed)
    src,origin=joint.origin(side)
    bank=training_bank(side,src)
    mates=np.load(src/"mate.npy",allow_pickle=False)
    nL=b.ROLES[side][0]
    if hasattr(study,"sample"):
        sampler=study.sample(mates,nL,side,seed,src)
    else:
        sampler=TwoVisits(mates,nL,side,True,seed=seed)
        sampler.trace=load_trace(side,len(mates))
    ref,exact,project=b.get_reader(side)
    if hasattr(study,"begin_reader"):
        study.begin_reader(ref)
    cache=clean.read_cache(side,b.RUNS/clean.RUN/side)
    model=ActionN5 if study is None else study.model
    g=model("AF0" if arm in ACTION_CONTROLS else arm,origin/"final.pt").cuda()
    total=STEPS[side]
    opts=[torch.optim.AdamW(g.optimizer_groups(),fused=True,weight_decay=.0005)]
    sched=[torch.optim.lr_scheduler.CosineAnnealingLR(opts[0],total,eta_min=3e-6)]
    nets=[g]
    labels=student=None
    if arm in TUNED:
        iq,_,labels=b.roles(side,"L_s",labels=True)
        if side=="wisig":
            norm=iq/np.sqrt(np.mean(abs(iq)**2,axis=1,keepdims=True))
            if not np.allclose(norm,bank[:nL,0],rtol=1e-5,atol=2e-6):
                raise ValueError("Wrong L_s physical row order")
        student=fine_reader(ref,side)
        opts.append(torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],
                        lr=.000002,fused=True,weight_decay=.0005))
        sched.append(torch.optim.lr_scheduler.CosineAnnealingLR(opts[-1],total,eta_min=1e-7))
        nets.append(student)
    accepted=exposure=0
    half=8 if side=="lora" else 48
    start=time.monotonic()
    for step in range(1,(1 if smoke else total)+1):
        batch=sampler(bank,mates,nL,None,half,side)
        if smoke:
            with torch.no_grad():
                y=batch[2]
                plain=load(origin/"final.pt",Many("N5")).cuda()
                torch.testing.assert_close(plain(y),g(y),rtol=1e-5,atol=1e-6)
                for j,v in ((11,batch[3]),(12,y-batch[3])):
                    torch.testing.assert_close(batch[5][...,j],power(v).reshape(len(y),-1,64).mean(-1),
                                               rtol=2e-5,atol=2e-6)
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        key=arm
        if study is not None:
            key=study.at_step(step,total)
            if hasattr(study,"clean_backward"):
                study.clean_backward(g,ref,student,project,side,batch,cache)
        value,keep=objective(g,key,ref,project,side,batch,cache,student,labels,nL,
                             alignment=getattr(study,"alignment",None),objectives=getattr(study,"objectives",None))
        if not value.isfinite():
            raise FloatingPointError("Nonfinite training loss")
        value.backward()
        for net in nets:
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            if smoke and norm<=0:
                raise ValueError("Missing gradient")
        if smoke and hasattr(study,"check_gradient"):
            study.check_gradient(g)
        elif smoke and g.path is not None and g.path.out[-1].weight.grad.abs().sum()<=0:
            raise ValueError("No action gradient")
        for opt,schedule in zip(opts,sched):
            opt.step()
            schedule.step()
        accepted+=int(keep.view(2,half)[:,half//4:].sum().item())
        exposure+=2*(half-half//4)
        if step in (1,10) or step%400==0:
            print("FIT",side,row,step,total,float(value.detach()),round(time.monotonic()-start,1),
                  accepted,exposure,flush=True)
    if hasattr(study,"end_reader"):
        study.end_reader(ref)
    if smoke:
        with torch.no_grad():
            out,_=b.forward(ref if student is None else student,exact(g(batch[2])),side)
            if out.shape!=(len(y),b.CLASSES[side]) or not out.isfinite().all():
                raise ValueError("Bad source prediction")
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
        return
    coverage=sampler.coverage()
    sampler.validate_coverage(coverage)
    b.save(folder/"coverage.json",coverage)
    export(folder/"final.pt",g)
    if student is not None:
        export(folder/"reader.pt",student)
    b.save(folder/"frozen.json",dict(side=side,stage=row,steps=total,seed=seed,
        base_steps=6000+LONG_STEPS[side],source=str(src),parent=str(origin),teacher=True,
        reader_seed=clean.reader_seed(side),pseudo_accepted=accepted,pseudo_exposure=exposure,
        U_label_reads=0,target_reads=0,labelled_identity_updates=student is not None,
        g_updated=True,f_updated=student is not None,student_to_g=arm in FEEDBACK,
        feedback_steps=study.feedback_steps(total) if study else (total if arm in FEEDBACK else 0),
        params=sum(t.numel() for t in g.parameters()),
        trainable=sum(t.numel() for m in nets for t in m.parameters() if t.requires_grad),
        peak_MiB=torch.cuda.max_memory_allocated()//2**20,seconds=time.monotonic()-start))
    print("FROZEN",side,row,flush=True)


def run(action,side,arm=None,*,seed=SEED,row=None,run_id=RUN,study=None):
    row=row or arm
    allowed=ARMS if run_id==RUN else ARMS+ACTION_CONTROLS
    if side not in b.SIDES or (action!="smoke" and arm not in allowed):
        raise ValueError("Unknown action study row")
    if action=="smoke":
        return train(side,arm or "AF7",None,smoke=True,seed=seed,row=row,study=study)
    folder=b.RUNS/run_id/side/row
    if action=="train":
        train(side,arm,folder,seed=seed,row=row,study=study)
    elif action=="predict":
        src,parent=joint.origin(side)
        m=b.read(folder/"frozen.json")
        keys=("side","stage","steps","seed","source","parent","reader_seed","f_updated",
              "student_to_g","target_reads","U_label_reads")
        if tuple(m[k] for k in keys)!=(side,row,STEPS[side],seed,str(src),str(parent),
                clean.reader_seed(side),arm in TUNED,arm in FEEDBACK,0,0):
            raise ValueError("Incompatible action checkpoint")
        model=ActionN5 if study is None else study.model
        net=load(folder/"final.pt",model("AF0" if arm in ACTION_CONTROLS else arm)).cuda().eval().requires_grad_(False)
        reader=folder/"reader.pt" if arm in TUNED else None
        predict_native(side,row,folder,net,reader_path=reader)
    elif action=="score" and side=="wisig":
        from score import score
        score(folder,side,row)
    else:
        raise ValueError("LoRa is scored independently on the workstation")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
        joint.N5_RUN=WISIG_PARENT
    run(*sys.argv[1:])
