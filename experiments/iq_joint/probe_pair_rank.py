"""Probe relative branch scores on the existing source calibrations without queries."""
import json
import torch
import bindings as b
import candidate_benefit_run as bank
from action_surface_run import coverage
from pair_rank import ARMS,RankHead,origin
from pair_rank_run import metadata,RUN


@torch.no_grad()
def analyze(side):
    batches=[]
    for i in range(bank.SHARDS):
        d=torch.load(b.RUNS/bank.RUN/side/f"shard{i}.pt",map_location="cpu",weights_only=True)
        if d["index"]!=i or d["meta"]!=bank.metadata(side,bank.ARMS[0]):
            raise ValueError("Invalid source data")
        batches.append(d["data"])
    ctx,local,target,info=[torch.cat(v) for v in zip(*batches,strict=True)]
    coverage(side,info)
    rx=info[:,1]
    rows=[]
    for k in ARMS:
        path=b.RUNS/RUN/side/k
        actual=b.read(path/"frozen.json")
        if any(actual.get(name)!=v for name,v in metadata(side,k).items()):
            raise ValueError("Invalid ranking calibration")
        head=RankHead(k).eval()
        if origin(k)==k:
            w=torch.load(path/"final.pt",weights_only=True,map_location="cpu")
            head.load_state_dict({name[5:]:p for name,p in w.items() if name.startswith("head.")})
            full=torch.cat([head(x,y) for x,y in zip(ctx.split(64),local.split(64),strict=True)],1)
            held=full[rx,torch.arange(len(rx))].unsqueeze(0)
        for mode,scores in (("held",held),("all_heads",full)):
            pick=head.select(scores,ctx[:,0,-1])
            outcomes=torch.cat((torch.zeros_like(target[:,:1]),target),1)
            selected=outcomes[torch.arange(len(rx)),pick]
            scope=target if head.unrestricted else target[:,:4]
            allowed=ctx[:,0,-1]>0
            recoverable=(scope[:,:,2]>0).any(1)&allowed
            for group,mask in (("clean",info[:,3]<0),("corrupt",info[:,3]>=0),("low_urban",info[:,3]==5),
                               ("low_suburban",info[:,3]==2),*[("rx"+str(j),(info[:,3]>=0)&(rx==j)) for j in range(5)]):
                counts=torch.bincount(pick[mask],minlength=9)
                y=selected[mask]
                rows.append(dict(side=side,key=k,folds=mode,group=group,n=int(mask.sum()),
                                 fixed=int((y[:,2]>0).sum()),harmed=int((y[:,3]>0).sum()),
                                 possible=int(recoverable[mask].sum()),
                                 observed_gain=float((y[:,0]-y[:,1]).mean()),
                                 **dict(zip(("TC1",*[f"TR{i}" for i in range(8)]),counts.tolist(),strict=True))))
    return rows


if __name__=="__main__":
    torch.set_num_threads(4)
    print(json.dumps([v for side in ("wisig","lora") for v in analyze(side)]))
