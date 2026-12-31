"""One fixed source-only decision per dataset before launching any formal prediction."""
import time

import numpy as np
import torch

from common import DOSE,REFIT,CROSSFIT,BLEND,PHYSICAL,ANCHOR,COMMITTEE,RUN,STACK,RXOUT,PERIODIC,CONSENSUS,CARRIER,MODAL,DATA,N,SIDE,VIEWS,check,read,save
from choice import select
if STACK:
    from stacked import A,ARMS,ROOT,RADIOS,choose_transfer
    if COMMITTEE:
        from committee import A
    if DOSE:
        from dose import A
        from refit import support_rows
    elif REFIT:
        from refit import A,support_rows
    elif BLEND:
        from blend import A
elif RXOUT:
    from receiver import A,ARMS,ROOT,RECEIVERS,choose_receiver
elif PERIODIC:
    from periodic import A,ARMS,ROOT
elif CONSENSUS:
    from consensus import A,ARMS,ROOT
elif MODAL:
    from modal import A,ARMS,ROOT
else:
    from choice import A,ARMS,ROOT
from rec_model import distance
from train import tensor
from validation import episodes


def choose(results):
    eligible=[a for a in ARMS if results[a]["six"]>0 and results[a]["clean"]>=-.005-1e-9
              and results[a]["worst_rx"]>=-.02 and results[a]["open"]>=-.005]
    return max(eligible,key=lambda a:results[a]["six"]) if eligible else "PARENT"


@torch.no_grad()
def validate(port,gates,excluded=False):
    tic=time.perf_counter()
    src=DATA/"validation"/SIDE
    cfg=read(src/"complete.json")
    check(cfg["role"]=="V" and cfg["side"]==SIDE and cfg["crop"]==[24,24+N[SIDE]]
          and cfg["additional_shift"]==0 and cfg["n"]==(1080 if SIDE=="wisig" else 600),"source V")
    stats={a:{} for a in ARMS}
    by_rx={a:[] for a in ARMS}
    step=48 if SIDE=="wisig" else 16
    with np.load(src/"panel.npz",allow_pickle=False) as data:
        tx,rx=data["tx"],data["rx"]
        if STACK:
            check(tuple(np.unique(rx).tolist())==RADIOS,"wrong fold order")
        if RXOUT:
            check(tuple(np.unique(rx).tolist())==RECEIVERS,"wrong V receiver order")
        labels=torch.tensor(tx.tolist(),device="cuda")
        groups=torch.tensor(np.searchsorted(np.unique(rx),rx).tolist(),device="cuda")
        check(len(np.unique(rx))==5 and len(tx)==cfg["n"],"source receivers")
        clean=data["clean"]
        for view,raw in zip(VIEWS,[clean,*data["y"].transpose(1,0,2)]):
            pred,feats,err,take,codes,ramp=[],[],[],[],[],[]
            for i in range(0,len(tx),step):
                y=tensor(raw[i:i+step]).cuda()
                z,x,p=port.heldout(y,groups[i:i+step].cpu()) if excluded else port(y)
                if MODAL:
                    codes.append(x[:,128:])
                gold=tensor(clean[i:i+step]).cuda()
                if CROSSFIT and excluded:
                    take.append(torch.stack([g.fold_actions(x) for g in gates.values()],1))
                else:
                    take.append(torch.stack([g(x,p) for g in gates.values()],1))
                parts=[port.exact(t) for t in z.flatten(0,1).split(160 if SIDE=="wisig" else 64)]
                logits,h=[torch.cat(t) for t in zip(*parts)]
                check(torch.isfinite(logits).all() and torch.isfinite(h).all(),"invalid V")
                if CARRIER or CONSENSUS or PERIODIC:
                    from carrier import reference_rotation
                    aligned=gold*reference_rotation(z[:,0],gold).conj()
                    ramp.append(distance(z.flatten(0,1),aligned.repeat_interleave(A,0)).view(-1,A))
                pred.append(logits.argmax(1).view(-1,A))
                feats.append(h.reshape(len(z),A,-1))
                err.append(distance(z.flatten(0,1),gold.repeat_interleave(A,0)).view(-1,A))
            hit=torch.cat(pred)==labels[:,None]
            h=torch.cat(feats)
            e=torch.cat(err)
            idx=torch.cat(take)
            reference=episodes(h[:,0],tx,rx,open_stats=ANCHOR)
            baseline=reference["open_margin"]
            supports=support_rows(port,raw,tx,rx,step) if REFIT and excluded else None
            for j,a in enumerate(gates):
                ix=idx[:,j]
                folds=None
                if CROSSFIT and excluded:
                    folds=h.gather(1,ix[:,:,None].expand(-1,-1,h.size(2))).transpose(0,1)
                    ix=ix.gather(1,groups[:,None]).flatten()
                if supports is not None:
                    folds=select(h,ix).unsqueeze(0).expand(len(supports),-1,-1).clone()
                    for k,(rows,bank) in enumerate(supports):
                        folds[k,rows]=select(bank,ix[rows])
                good=select(hit,ix)
                diff=good.long()-hit[:,0].long()
                counts=[int(diff[groups==k].sum()) for k in range(5)]
                if view!="clean":
                    by_rx[a].append(counts)
                def ordered(values):
                    return torch.cat((values[:,[1,3,2,0,4]],select(values,ix)[:,None]),1).float().mean(0).tolist()
                stats[a][view]=dict(n=len(tx),step_accuracy=ordered(hit),phase_aligned_error=ordered(e),
                     fix=int((good&~hit[:,1]).sum()),harm=int((~good&hit[:,1]).sum()),
                     parent_fix=int((diff==1).sum()),parent_harm=int((diff==-1).sum()),
                     available=int((hit.any(1)&~hit[:,0]).sum()),actions=ix.bincount(minlength=A).tolist(),
                     parent_open_margin=baseline,**episodes(select(h,ix),tx,rx,open_stats=ANCHOR,fold_embeddings=folds))
                if CROSSFIT:
                    stats[a][view].update(crossfit=True)
                if PHYSICAL:
                    from physics_bank import allowed
                    stats[a][view].update(physical=True,
                        available=int((hit[:,allowed(a)].any(1)&~hit[:,0]).sum()))
                if ANCHOR:
                    stats[a][view].update({"parent_"+k:v for k,v in reference.items() if k.startswith("proxy_")})
                if STACK:
                    stats[a][view].update(stacked=True,committee=COMMITTEE,blend=BLEND,dose=DOSE,excluded=excluded,by_rx=counts)
                if RXOUT:
                    stats[a][view].update(rxout=True,by_rx=counts)
                if CARRIER or CONSENSUS or PERIODIC:
                    aligned_err=torch.cat(ramp)
                    stats[a][view].update(carrier=CARRIER,consensus=CONSENSUS,periodic=PERIODIC,parent_ramp_error=float(aligned_err[:,0].mean()),
                                          ramp_error=float(select(aligned_err,ix).mean()))
                if MODAL:
                    c=port.heads[a].context(torch.cat(codes))
                    probe_tx,probe_rx,swap=port.probes[a]
                    stats[a][view].update(tx_probe=float(((c@probe_tx).argmax(1)==labels).float().mean()),
                        rx_probe=float(((c@probe_rx).argmax(1)==groups).float().mean()),
                        condition_var=float(c.var(0).mean()),modal=True,swap=swap)
            print("SOURCE_V",view,[stats[a][view]["parent_fix"]-stats[a][view]["parent_harm"] for a in gates],
                  flush=True)
    results={}
    for arm,rows in stats.items():
        change=np.array([r["parent_fix"]-r["parent_harm"] for r in rows.values()])/len(tx)
        raw=np.array([r["fix"]-r["harm"] for r in rows.values()])/len(tx)
        opened=np.mean([r["open_margin"]-r["parent_open_margin"] for k,r in rows.items() if k!="clean"])
        rx_delta=np.sum(by_rx[arm],0)/(6*np.unique(rx,return_counts=True)[1])
        results[arm]=dict(six=change[1:].mean(),clean=change[0],open=opened,
                          worst_rx=rx_delta.min(),per_rx=rx_delta.tolist())
        if ANCHOR:
            for key in ("proxy_auc","proxy_oscr","proxy_car","proxy_far"):
                results[arm][key]=float(np.mean([r[key]-r["parent_"+key] for v,r in rows.items() if v!="clean"]))
        filename="excluded.json" if excluded else "validation.json"
        save(ROOT/arm/filename,dict(side=SIDE,arm=arm,views=rows,clean_delta=raw[0],six_delta=raw[1:].mean(),
             parent_clean_delta=change[0],parent_six_delta=change[1:].mean(),seconds=time.perf_counter()-tic,
             peak_mib=torch.cuda.max_memory_reserved()//2**20,
             **(dict(swap_self_correct_wrong_zero=port.probes[arm][2]) if MODAL else {})))
    if excluded:
        save(ROOT/"excluded.json",dict(run=RUN,side=SIDE,results=results,query_reads=0))
        return
    if STACK:
        checks=read(ROOT/"excluded.json")
        check(checks["run"]==RUN and checks["side"]==SIDE and checks["query_reads"]==0,"different fold")
        selected=choose_transfer(results,checks["results"])
    else:
        selected=choose_receiver(results,stats) if RXOUT else choose(results)
    save(ROOT/"selected.json",dict(side=SIDE,results=results,selected=selected,query_reads=0,
         peak_mib=torch.cuda.max_memory_reserved()//2**20))
