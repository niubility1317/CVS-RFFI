"""Share identical packet computations only inside one side's fixed seven-view matrix."""
import time
import numpy as np
import torch

from common import DOSE, REFIT, CROSSFIT, BLEND, COMMITTEE, STACK, RXOUT, PERIODIC, CONSENSUS, MODAL, CROP, N, RUN, SIDE, SEEDS, VIEWS, check, read, reader_api, save
if DOSE:
    from dose import A, ARMS, ROOT, load, outputs as fixed_rows
elif REFIT:
    from refit import A, ARMS, ROOT, load, outputs as fixed_rows
elif CROSSFIT:
    from crossfit import A, ARMS, ROOT, Portfolio, load_gate, select
elif BLEND:
    from blend import A, ARMS, ROOT, load, outputs as fixed_rows
elif COMMITTEE:
    from committee import A, ARMS, ROOT, load, outputs as fixed_rows
elif STACK:
    from stacked import A, ARMS, ROOT, Portfolio, load_gate, select
elif RXOUT:
    from receiver import A, ARMS, ROOT, load, outputs as fixed_rows
elif PERIODIC:
    from periodic import A, ARMS, ROOT, load, outputs as fixed_rows
elif CONSENSUS:
    from consensus import A, ARMS, ROOT, load, outputs as fixed_rows
elif MODAL:
    from modal import A, ARMS, ROOT, Portfolio, load_teacher, outputs as modal_rows
else:
    from choice import A, ARMS, ROOT, Portfolio, load_gate, select
from choice_fit import MICRO, peak
from evaluation import batch_decisions, observations

ROWS=("PARENT",*ARMS)


@torch.no_grad()
def benchmark(port,gates):
    # Timed on source-free data. WAVE does not call PAMF for action selection.
    probe=torch.randn(1,N[SIDE],device="cuda",dtype=torch.complex64)
    result={}
    for arm in ROWS:
        times=[]
        if arm=="WAVE":
            active=port.guide
            port.guide=None
        for j in range(60):
            torch.cuda.synchronize()
            tic=time.perf_counter()
            if arm=="PARENT":
                port.base(probe)
            elif BLEND or COMMITTEE or MODAL or CONSENSUS or PERIODIC:
                port.single(arm,probe)
            else:
                waves,x,p=port(probe)
                select(waves,gates[arm](x,p))
            torch.cuda.synchronize()
            if j>=10:
                times.append((time.perf_counter()-tic)*1000)
        if arm=="WAVE":
            port.guide=active
        result[arm]=dict(b1_median_ms=float(np.median(times)),b1_p95_ms=float(np.percentile(times,95)))
    return result


def shared_batch(api,models,port,gates,y):
    waves,x,p=port(y)
    check(torch.isfinite(x).all() and torch.isfinite(waves).all(),"nonfinite features")
    idx=torch.stack([torch.zeros(len(y),device=y.device,dtype=torch.long),*(g(x,p) for g in gates.values())],1)
    flat=idx+torch.arange(len(y),device=y.device)[:,None]*A
    use,inverse=torch.unique(flat,return_inverse=True)
    selected=waves.flatten(0,1)[use]
    pred=torch.cat([batch_decisions(api,models,t,SIDE) for t in selected.split(MICRO)])
    return pred[inverse.cpu()],idx.cpu()


@torch.no_grad()
def predict(view):
    frozen=read(ROOT/"selected.json")
    check(frozen["side"]==SIDE and set(frozen["results"])==set(ARMS) and frozen["query_reads"]==0,
          "source comparison incomplete")
    api=reader_api(SIDE)
    if BLEND or COMMITTEE or CONSENSUS or PERIODIC:
        port=load(api)
        gates=fixed_rows()
    elif MODAL:
        port=Portfolio(api,{a:load_teacher(a) for a in ARMS})
        gates=modal_rows()
    else:
        port=Portfolio(api)
        gates={a:load_gate(a) for a in ARMS}
    models=list(api.paper.readers(SIDE))
    check(tuple(m[0] for m in models)==SEEDS,"wrong readouts")
    if view=="clean":
        save(ROOT/"timing.json",benchmark(port,gates))
    start=time.perf_counter()
    outputs={}
    counts=torch.zeros(len(ROWS),A,dtype=torch.long)
    total=0
    for group,k,x in observations(SIDE,api):
        if k!=view:
            continue
        n=168000 if SIDE=="wisig" else 2000
        check(x.shape==(n,N[SIDE]) and x.dtype==np.complex64,"wrong input")
        batches=[]
        for i in range(0,n,MICRO):
            pred,idx=shared_batch(api,models,port,gates,api.b.tensor(x[i:i+MICRO]))
            batches.append(pred)
            counts+=torch.nn.functional.one_hot(idx,A).sum(0)
            total+=len(pred)
            if i==0 or i//MICRO%128==0:
                print("PREDICT",view,group,total,round(time.perf_counter()-start,2),peak(),flush=True)
        outputs[group+"__"+view]=np.from_dlpack(torch.cat(batches)).copy()
    check(total==(168000 if SIDE=="wisig" else 30000) and len(outputs)==(1 if SIDE=="wisig" else 15),
          "incomplete scene")
    with (ROOT/(view+".npz")).open("xb") as f:
        np.savez(f,**outputs)
    save(ROOT/(view+".json"),dict(side=SIDE,view=view,packets=total,counts=counts.tolist(),rows=ROWS,
         truth_read=False,peak_mib=peak(),seconds=time.perf_counter()-start))


def merge():
    # Close all seven views for every row before allowing the CPU score stage.
    records={}
    outputs={}
    for v in VIEWS:
        c=read(ROOT/(v+".json"))
        check((c["side"],c["view"],tuple(c["rows"]),c["truth_read"])==(SIDE,v,ROWS,False),
              "wrong view predictions")
        records[v]=c
        with np.load(ROOT/(v+".npz"),allow_pickle=False) as f:
            for key in f.files:
                x=f[key]
                check(key.endswith("__"+v) and x.shape==((168000 if SIDE=="wisig" else 2000),len(ROWS),3)
                      and key not in outputs and x.dtype==np.uint8,"bad prediction shard")
                outputs[key]=x
    check(len(outputs)==(7 if SIDE=="wisig" else 105),"missing predictions")
    (ROOT/"PARENT").mkdir()
    timing=read(ROOT/"timing.json")
    for j,a in enumerate(ROWS):
        result={key:x[:,j].copy() for key,x in outputs.items()}
        if SIDE=="wisig":
            result["ids"]=np.load(CROP/"ids.npy",allow_pickle=False)
        with (ROOT/a/"predictions.npz").open("xb") as f:
            np.savez(f,**result)
        save(ROOT/a/"predicted.json",dict(run=RUN,arm=a,side=SIDE,seeds=SEEDS,truth_read=False,
             packets=sum(c["packets"] for c in records.values()),seconds=sum(c["seconds"] for c in records.values()),
             peak_mib=max(c["peak_mib"] for c in records.values()),actions={v:c["counts"][j] for v,c in records.items()},
             shared=True,**timing[a]))
    save(ROOT/"merged.json",dict(side=SIDE,rows=ROWS,views=VIEWS,truth_read=False))
