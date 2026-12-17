"""Replicate every pair-ranking rule. Four independent decisions share frozen IQ features."""
import sys
import time

import numpy as np
import torch
import bindings as b
import pair_rank_run as parent
from candidate_benefit import choose
from fit import policy,load
from iq_inverse import power
from measure_run import held
from panel import RANK_REPEATS as ARMS,PANEL
from predict import decide

RUN="20261217-phase1-iq-rank-repeats-wisig-lora-m64-r77"
SEEDS={"B":2026122103,"C":2026122104}


def first(key):
    if key not in ARMS:
        raise ValueError("Invalid rank replicate")
    return parent.origin(key[:-1])+key[-1]


def group(key):
    lead=first(key)
    start=ARMS.index(lead)
    return ARMS[start:start+4]


def metadata(side,key):
    lead=first(key)
    return dict(parent.metadata(side,key[:-1]),stage=key,seed=SEEDS[key[-1]],origin=lead,
                shared_prediction=lead)


def selections(net,heads,y):
    candidates,ctx,local=net.pool(y)
    scores=net.head(ctx,local)
    return candidates,[h.select(scores,ctx[:,0,-1]) for h in heads]


def classify(y,candidates,picks,ref,exact,side):
    # Preserve the original full raw + restored batch, including order and padding.
    # Reuse a decision only if the selected waveform indices match throughout a batch.
    seen=[]
    result=[]
    for ix in picks:
        match=next((i for i,prev in enumerate(seen) if torch.equal(prev,ix)),None)
        if match is not None:
            result.append(result[match])
        else:
            z=choose(candidates,ix)
            if not z.isfinite().all():
                raise FloatingPointError("Nonfinite selected waveform")
            pred=decide(ref,exact(torch.cat((y,z))),side).chunk(2)
            edit=(power(z-y).mean(1)/power(y).mean(1).clamp_min(1.e-18)).sqrt()
            result.append(np.asarray(torch.stack((*pred,edit),1).cpu().tolist(),dtype=np.float32))
        seen.append(ix)
    return result


@torch.no_grad()
def smoke(side):
    # Use real same-side parents and the original first ranking fit as an offline control.
    keys=group("PR0B")
    folder=b.RUNS/parent.RUN/side
    net=load(folder/"PR0"/"final.pt",parent.Recovery("PR0",b.N[side])).eval().requires_grad_(False).cuda()
    _,_,_,_,_,info=parent.parent.bank(side,with_ids=True)
    ids=info[info[:,2]==5,0][:12]
    y=b.tensor(parent.training_bank(side,b.source_parent(side))[ids.tolist(),1])
    ref,exact,_=b.get_reader(side)
    guard=parent.FrozenStudy("FG04")
    guard.begin_reader(ref)
    heads=[parent.RankHead(k[:-1]) for k in keys]
    candidates,picks=selections(net,heads,y)
    shared=classify(y,candidates,picks,ref,exact,side)
    for k,ix,result in zip(keys,picks,shared,strict=True):
        other=load(folder/k[:-1]/"final.pt",parent.Recovery(k[:-1],b.N[side])).eval().requires_grad_(False).cuda()
        z=other(y)
        torch.testing.assert_close(choose(candidates,ix),z,rtol=0,atol=0)
        pred=decide(ref,exact(torch.cat((y,z))),side).chunk(2)
        np.testing.assert_array_equal(result[:,:2],np.asarray(torch.stack(pred,1).cpu().tolist()))
        del other
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,"shared groups checked",len(heads),flush=True)


@torch.no_grad()
def predict(side,lead):
    folder=b.RUNS/RUN/side
    keys=group(lead)
    net=load(folder/lead/"final.pt",parent.Recovery(lead[:-1],b.N[side]))
    heads=[]
    for key in keys:
        actual=b.read(folder/key/"frozen.json")
        if any(actual.get(k)!=v for k,v in metadata(side,key).items()):
            raise ValueError("Wrong seed, side, fitting or rule")
        # The selection may be shared only across numerically identical frozen states.
        if key!=lead:
            state=torch.load(folder/key/"final.pt",map_location="cpu",weights_only=True)
            common=net.state_dict()
            if common.keys()!=state.keys() or any(not torch.equal(common[k],state[k]) for k in common):
                raise ValueError("Attempt to share different ranking weights")
        heads.append(parent.RankHead(key[:-1]))
    net=net.eval().requires_grad_(False).cuda()
    ref,exact,_=b.get_reader(side)
    # Native held summaries are individual diagnostics of each actual rule.
    for key in keys:
        model=parent.Recovery(key[:-1],b.N[side])
        model.pool=net.pool
        model.head.load_state_dict(net.head.state_dict())
        held(side,key,folder/key,model.eval().requires_grad_(False).cuda(),ref,exact)
    start=time.monotonic()
    values=[{} for _ in keys]
    batch=32 if side=="lora" else 256
    calls=0
    for name,view,x,ids in b.observed(side,panel=True):
        records=[[] for _ in keys]
        for i in range(0,len(x),batch):
            y=b.tensor(x[i:i+batch])
            candidates,picks=selections(net,heads,y)
            outputs=classify(y,candidates,picks,ref,exact,side)
            calls+=len(set(map(id,outputs)))
            for rows,item in zip(records,outputs,strict=True):
                rows.append(item)
        for data,rows in zip(values,records,strict=True):
            data[name+"__"+view]=np.concatenate(rows)
            if ids is not None and view=="clean":
                data[name+"__ids"]=ids
        print("PREDICT_GROUP",side,lead,name,view,len(x),round(time.monotonic()-start,2),flush=True)
    seconds=time.monotonic()-start
    for key,data in zip(keys,values,strict=True):
        dest=folder/key
        with (dest/"predictions.npz").open("xb") as f:
            np.savez_compressed(f,**data)
        b.save(dest/"complete.json",dict(side=side,arm=key,views=list(b.VIEWS),modes=["raw","restored"],
               truth_read=False,seconds=seconds,panel=PANEL,shared_prediction=lead,reader_batches=calls))
        print("PREDICTIONS_FROZEN",side,key,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Wrong dataset")
    if stage=="smoke":
        return smoke(side)
    if stage=="score" and side=="wisig":
        from score import score
        metadata(side,key)
        return score(b.RUNS/RUN/side/key,side,key)
    if key!=first(key):
        raise ValueError("Only group leads own fitting and prediction")
    if stage=="train":
        for k in group(key):
            parent.fit_or_bind(side,k[:-1],b.RUNS/RUN/side/k,definition=metadata,stage=k)
    elif stage=="predict":
        predict(side,key)
    else:
        raise ValueError("Invalid stage or score location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
