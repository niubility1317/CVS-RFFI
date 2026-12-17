"""Read-only action diagnostics on calibration features. No query or transmitter truth."""
import json
import torch
import bindings as b
from candidate_benefit import ARMS,Benefits
from candidate_benefit_run import RUN,SHARDS,metadata
from action_surface_run import coverage


def summary(head,ctx,local,rx,guard):
    out=torch.cat([head(x,f) for x,f in zip(ctx.split(80),local.split(80),strict=True)],1)
    oof=out[rx,torch.arange(len(rx))]
    def value(x):
        kl=x[...,0]-x[...,1]
        return .5*(kl+x[...,2]-2*x[...,3]) if guard else kl
    return value(oof),value(out).mean(0)


@torch.no_grad()
def analyze(side):
    root=b.RUNS/RUN/side
    banks=[]
    for i in range(SHARDS):
        d=torch.load(root/f"shard{i}.pt",weights_only=True,map_location="cpu")
        if d["index"]!=i or d["meta"]!=metadata(side,ARMS[0]):
            raise ValueError("Mismatched source features")
        banks.append(d["data"])
    ctx,local,labels,info=[torch.cat(x) for x in zip(*banks,strict=True)]
    coverage(side,info)
    rx=info[:,1]
    output=[]
    for key in ARMS:
        head=Benefits(key)
        d=b.read(root/key/"frozen.json")
        if any(d.get(k)!=v for k,v in metadata(side,key).items()):
            raise ValueError("Wrong benefit policy")
        w=torch.load(root/key/"final.pt",weights_only=True,map_location="cpu")
        head.load_state_dict({k[5:]:v for k,v in w.items() if k.startswith("head.")})
        held,full=summary(head.eval(),ctx,local,rx,head.guard)
        for name,score in (("held",held),("all_heads",full)):
            top,ix=score.max(1)
            use=top>0
            if head.hold:
                use &= ctx[:,0,-1]>0
            chosen=labels[torch.arange(len(ix)),ix,:]*use[:,None]
            for group,keep in (("clean",info[:,3]<0),("corrupt",info[:,3]>=0),
                               ("low_urban",info[:,3]==5),("low_suburban",info[:,3]==2)):
                y=chosen[keep]
                picked=(ix[keep]+1)*use[keep].long()
                counts=torch.bincount(picked,minlength=9)
                gains=(y[:,0]-y[:,1]).mean()
                output.append(dict(side=side,key=key,folds=name,group=group,n=int(keep.sum()),
                                   fix=int((y[:,2]>0).sum()),harm=int((y[:,3]>0).sum()),
                                   possible=int((labels[keep,:,2]>0).any(1).sum()),
                                   predicted_top=float(top[keep].mean()),observed_gain=float(gains),
                                   **dict(zip(("TC1",*[f"TR{i}" for i in range(8)]),counts.tolist(),strict=True))))
    return output


if __name__=="__main__":
    torch.set_num_threads(4)
    print(json.dumps([rec for s in ("wisig","lora") for rec in analyze(s)]))
