"""Continue from a deployed same-side PAGR, retaining its physical and learned paths."""
import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from common import (ARMS, ORIGINAL, PROJECT, BASE, BATCHES, DATA, K, N, RUN, SEED, SIDE, VIEWS, check,
                    read, reader_api, save, source)
from inherited import PARENTS, RECIPE, create, foundation, load_recovery, rms
from train import batches, checked, guidance, stream, tensor
from validation import episodes
from rec_model import distance, unit


def smoke(side,arm,folder):
    y,t=next(batches(side,arm,0))
    inp=checked(side,y,t)[0][:4].cuda()
    api=reader_api(side)
    project,exact=guidance(api,side)
    base=foundation(side,"cuda")
    with torch.no_grad():
        target=base(inp)
        expected=exact(target)[0]
    # Every warm start including the optional unrolled update must reproduce its parent.
    for key in ARMS:
        model=create(api,side,key,"cuda")
        z=model(inp)
        torch.testing.assert_close(z,target,rtol=1e-5,atol=2e-6)
        a,h=project(z)
        check(a.shape==expected.shape==(4,K[side]) and torch.isfinite(a).all(),"reader")
        (a.square().mean()+h.square().mean()).backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        check(norm>0,"no parent refinement gradient: "+key)
        print("INHERITED",side,key,float((z-target).abs().max()),float(norm),flush=True)
    save(folder/"smoke.json",dict(side=side,parent=str(PARENTS[side]),arms=ARMS,query_reads=0,status="PASS"))


def objective(net,parent,guide,y,x,tx):
    # Input: m independent physical packets, each with three channel draws.
    n=len(x)
    received=torch.cat([y.flatten(0,1),x])
    pg,obs,tc,features=net.parts(received)
    out,_=net.refine(pg,obs,tc,features)
    with torch.no_grad():
        if net.read:
            original=parent(received)
        else:
            # Avoid an extra pass when only the gain layer can change inside PAGR.
            original=pg.detach()
            if net.parent.adjust.weight.requires_grad:
                # Parent includes the original four-way readout coefficients.
                original=parent(received)
        old,h0=guide(original)
        truth,clean_f=guide(x)
        anchor=torch.cat([clean_f.repeat_interleave(3,0),clean_f])
    logits,h=guide(out)
    dist=1-F.cosine_similarity(h,anchor)
    before=1-F.cosine_similarity(h0,anchor)
    wave=distance(out[:3*n],x.repeat_interleave(3,0)).mean()
    clean=distance(out[3*n:],x).mean()
    # The clean packet provides a soft target for U, never a hidden transmitter ID.
    logits0=torch.cat([truth.repeat_interleave(3,0),truth])
    kd=F.kl_div(F.log_softmax(logits/2,1),F.softmax(logits0/2,1),reduction="batchmean")*4
    preserve=F.relu(dist-before-.002).mean()
    vs=F.normalize(h[:3*n],dim=1).reshape(n,3,-1)
    same=(1-(vs[:,0]*vs[:,1]).sum(1)).mean()
    delta=((out-original).abs().square().mean(1)/rms(original).flatten().square()).mean()
    visible=tx>=0
    scores=logits[:3*n].reshape(n,3,-1)[visible].flatten(0,1)
    labels=tx[visible].repeat_interleave(3)
    # The four L packets are in one rectangle. A microbatch may contain none.
    supervised=F.cross_entropy(scores,labels,reduction="sum")/12
    loss=(n/40)*(.18*wave+.35*clean+.40*dist[:3*n].mean()+.35*dist[3*n:].mean()
                +.025*kd+.50*preserve+.025*same+.30*delta)+.009*supervised
    stats=torch.stack([loss,wave*n/40,clean*n/40,dist.mean()*n/40,kd*n/40,
                       preserve*n/40,delta*n/40,supervised])
    return loss,stats.detach()


@torch.no_grad()
def validate(net,parent,side,arm,folder,exact):
    start=time.perf_counter()
    src=DATA/"validation"/side
    cfg=read(src/"complete.json")
    check(cfg["role"]=="V" and cfg["side"]==side and cfg["crop"]==[24,24+N[side]]
          and cfg["additional_shift"]==0,"source V")
    with np.load(src/"panel.npz",allow_pickle=False) as data:
        tx,rx=data["tx"],data["rx"]
        labels=torch.tensor(tx.tolist(),device="cuda")
        rows={}
        clean=data["clean"]
        step=48 if side=="wisig" else 16
        for view,raw in zip(VIEWS,[clean,*data["y"].transpose(1,0,2)]):
            pred,feats,base_feats,err=[],[],[],[]
            for i in range(0,len(raw),step):
                y=tensor(raw[i:i+step]).cuda()
                x=tensor(clean[i:i+step]).cuda()
                pg,obs,tc,f=net.parts(y)
                z,real=net.refine(pg,obs,tc,f)
                baseline=parent(y)
                order=(y,obs,tc,baseline,real,z)
                logits,h=exact(torch.cat(order))
                check(torch.isfinite(logits).all() and torch.isfinite(h).all(),"invalid source readout")
                pred.append(logits.argmax(1).reshape(len(order),len(y)).T)
                feats.append(h[-len(y):])
                base_feats.append(h[3*len(y):4*len(y)])
                err.append(torch.stack([distance(v,x) for v in order],1))
            hit=torch.cat(pred)==labels[:,None]
            rows[view]=dict(n=len(tx),step_accuracy=hit.float().mean(0).tolist(),
                 phase_aligned_error=torch.cat(err).mean(0).tolist(),
                 fix=int((hit[:,-1]&~hit[:,0]).sum()),harm=int((~hit[:,-1]&hit[:,0]).sum()),
                 parent_fix=int((hit[:,-1]&~hit[:,3]).sum()),parent_harm=int((~hit[:,-1]&hit[:,3]).sum()),
                 parent_open_margin=episodes(torch.cat(base_feats),tx,rx)["open_margin"],
                 **episodes(torch.cat(feats),tx,rx))
            print("SOURCE_V",view,rows[view]["step_accuracy"][3:],flush=True)
    values=np.array([d["step_accuracy"] for d in rows.values()])
    diff=values[:,-1]-values[:,0]
    delta=values[:,-1]-values[:,3]
    save(folder/"validation.json",dict(arm=arm,side=side,views=rows,clean_delta=diff[0],six_delta=diff[1:].mean(),
         parent_clean_delta=delta[0],parent_six_delta=delta[1:].mean(),seconds=time.perf_counter()-start,
         peak_mib=torch.cuda.max_memory_reserved()//2**20))


def continue_row(side,arm,folder):
    import shutil
    old = PROJECT/"runs"/ORIGINAL
    d = old/side/arm
    state = read(old/"state.json")
    key = f"fit-{side}-{arm}"
    check(state["failed"] and key not in state["running"],"original fit still owned")
    if key in state["done"]:
        cfg = read(d/"config.json")
        frozen = read(d/"frozen.json")
        valid = read(d/"validation.json")
        check((cfg["run"],cfg["arm"],cfg["side"],cfg["bank"],cfg["parent"],cfg["cycle"],cfg["seed"])==
              (ORIGINAL,arm,side,str(source(side,arm)),str(PARENTS[side]/"final.pt"),3,SEED)
              and frozen["source"]==cfg and frozen["step"]==6*BATCHES[side] and frozen["query_reads"]==0
              and valid["side"]==side and valid["arm"]==arm and not (d/"predicted.json").exists(),
              "incompatible original fit")
        folder.mkdir()
        for file in ("teacher.pt","config.json","frozen.json","validation.json","progress.json"):
            shutil.copyfile(d/file,folder/file)
        save(folder/"reuse.json",dict(from_run=ORIGINAL,arm=arm,side=side,scope="fit and V only"))
        print("REUSED_FROZEN",side,arm,ORIGINAL,flush=True)
        return
    if key in state["failed"]:
        text=(old/"logs"/(key+".log")).read_text()
        check("apply_lu_factor_batched_magma" in text and "twc_multipath.py" in text,
              "unrecognized previous failure")
        earlier=d if (d/"resume.pt").is_file() else None
    else:
        check(key in state["pending"] and not d.exists(),"unresolved row")
        earlier=None
    fit(side,arm,folder,restart=earlier)


def fit(side,arm,folder,restart=None):
    folder.mkdir()
    batches(side,arm,0)
    api=reader_api(side)
    guide,exact=guidance(api,side)
    torch.manual_seed(SEED)
    model=create(api,side,arm,"cuda")
    parent=copy.deepcopy(model.parent).eval().requires_grad_(False)
    params=[p for p in model.parameters() if p.requires_grad]
    groups=[dict(params=[p for k,p in model.named_parameters() if p.requires_grad and k.startswith(prefix)],
                 scale=rate) for prefix,rate in (("parent.adjust",.15),("parent.core.read",.035),
                                                  ("spectral",1.),("blend",.4))]
    opt=torch.optim.AdamW([g for g in groups if g["params"]],lr=.00035,weight_decay=.0001)
    check(sum(len(g["params"]) for g in opt.param_groups)==len(params)>0,"optimizer membership")
    count=BATCHES[side]
    total=6*count
    step=0
    if restart is not None:
        cfg=read(restart/"config.json")
        check(cfg["run"]==ORIGINAL and cfg["cycle"]==3 and cfg["seed"]==SEED and
              (cfg["arm"],cfg["side"],cfg["bank"],cfg["parent"])==
              (arm,side,str(source(side,arm)),str(PARENTS[side]/"final.pt")),"restart provenance")
        d=torch.load(restart/"resume.pt",map_location="cpu",weights_only=True)
        model.load_state_dict(d["teacher"],strict=True)
        opt.load_state_dict(d["optimizer"])
        step=d["step"]
        check(0<step<=total,"bad resume position")
        del d
    params_total=sum(p.numel() for p in model.parameters())
    micro=40 if side=="wisig" else 10
    save(folder/"config.json",dict(run=RUN,side=side,arm=arm,seed=SEED,params=params_total,
         trainable=sum(p.numel() for p in params),cycle=3,bank=str(source(side,arm)),total_steps=total,
         start_step=step,resume_from=str(restart) if restart else None,micro=micro,reader=2026092701 if side=="wisig" else 2026092702,
         parent=str(PARENTS[side]/"final.pt"),recipe=RECIPE,guide=True,query_reads=0,u_tx_reads=0,precision="FP32"))
    start=last=time.perf_counter()
    stats=np.zeros(4)
    acc=torch.zeros(8,device="cuda")
    since=first=step
    events=[]
    for visit in range(step//count,6):
        for j,cpu,decode,wait in stream(side,arm,visit,step%count):
            lr=.00035*min(1.,(step+1)/120)*(.05+.475*(1+math.cos(math.pi*step/total)))
            for g in opt.param_groups:
                g["lr"]=lr*g["scale"]
            t0,t1,t2=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
            t0.record()
            y,x,index,tx=[a.cuda(non_blocking=True) for a in cpu[:4]]
            y=y[index].reshape(40,3,-1)
            t1.record()
            opt.zero_grad(set_to_none=True)
            for k in range(0,40,micro):
                t=slice(k,k+micro)
                loss,values=objective(model,parent,guide,y[t],x[t],tx[t])
                loss.backward()
                acc+=values
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            t2.record()
            events.append((t0,t1,t2))
            stats[:2]+=[decode,wait]
            step+=1
            if step-first in (1,12,40) or step%100==0 or j+1==count:
                torch.cuda.synchronize()
                stats[2:]+=np.sum([[a.elapsed_time(b),b.elapsed_time(c)] for a,b,c in events],0)*.001
                events.clear()
                values=(acc/(step-since)).tolist()
                check(all(map(math.isfinite,values)),"nonfinite training")
                now=time.perf_counter()
                peak=torch.cuda.max_memory_reserved()//2**20
                row=dict(visit=visit,batch=j+1,step=step,total=total,lr=lr,losses=values,peak_mib=peak,
                         seconds=now-start,steps_s=(step-since)/(now-last),decode_wait_h2d_train_s=stats.tolist())
                tmp=folder/"progress.tmp"
                save(tmp,row)
                tmp.replace(folder/"progress.json")
                print("FIT",step,total,round(row["steps_s"],3),peak,*[round(v,6) for v in values],flush=True)
                acc.zero_()
                since,last=step,now
            if (j+1)%500==0 or j+1==count:
                tmp=folder/"resume.tmp"
                torch.save(dict(teacher=model.state_dict(),optimizer=opt.state_dict(),step=step),tmp)
                tmp.replace(folder/"resume.pt")
    check(step==total,"incomplete visits")
    with (folder/"teacher.pt").open("xb") as f:
        torch.save(dict(side=side,arm=arm,parent=str(PARENTS[side]/"final.pt"),recipe=RECIPE,
                        teacher=model.state_dict()),f)
    save(folder/"frozen.json",dict(step=step,visit=5,batch=count,cycle=3,query_reads=0,
         seconds=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_reserved()//2**20,
         params=params_total,decode_wait_h2d_train_s=stats.tolist(),source=read(folder/"config.json")))
    model=load_recovery(folder/"teacher.pt",api,side,"cuda")
    validate(model,parent,side,arm,folder,exact)
