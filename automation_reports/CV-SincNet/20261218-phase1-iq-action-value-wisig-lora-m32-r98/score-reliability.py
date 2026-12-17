"""Compare out-of-fold action scores with observed paired transitions. No target data."""
import json
from pathlib import Path
import sys
import torch
from action_value import ARMS,ACTIONS,Value,design,utility,weights


def run(root,side):
    source=[]
    for i in range(8):
        q=torch.load(str(root/side/f"shard{i}.pt"),map_location="cpu",weights_only=True,mmap=True)
        assert q["meta"]["side"]==side and q["index"]==i
        source.append(q["data"])
    x,t,info,prior=[torch.cat(v) for v in zip(*source,strict=True)]
    rx,scene=info[:,1],info[:,3]
    actual=(t[:,:,0]==1).float()-(t[:,:,0]==2).float()
    all_scores=[]
    for key in ARMS[::4]:
        p=root/side/key
        m=json.loads((p/'frozen.json').read_text())
        assert m["side"]==side and m["stage"]==key and m["updates"]==4800
        state=torch.load(str(p/"final.pt"),weights_only=True,map_location="cpu",mmap=True)
        net=Value().eval().requires_grad_(False)
        net.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith("head.")},strict=True)
        def one(stack,items,r):
            for layer in stack:
                if hasattr(layer,'weight'):
                    items=items@layer.weight[r]+layer.bias[r]
                else:
                    items=layer(items)
            return items
        scores=torch.zeros(len(x),ACTIONS)
        for r in range(5):
            for ix in (rx==r).nonzero().flatten().split(512):
                h=one(net.block,x[ix],r)
                features=torch.cat((h,h.mean(1,True).expand_as(h)),2)
                pred=one(net.read,features,r)
                scores[ix]=utility(pred,design(key)[0])
        # No receiver of an evaluated packet contributed to its score head.
        check=[v for v in json.loads((p/'receiver.json').read_text()) if v["scene"]>=0]
        blind=(scene>=0)
        for rule in ("best","positive","reverse","half","unit","double","constant"):
            if rule in ("best","positive"):
                index=weights(scores[None],rule)
            elif rule=="constant":
                index=torch.zeros_like(scores)
                for r in range(5):
                    train=(rx!=r)&blind
                    mean=actual[train].mean(0)
                    index[rx==r]=weights(mean[None,None],"best")[0]
            else:
                j=("reverse","half","unit","double").index(rule)
                z=scores.masked_fill((torch.arange(ACTIONS)%4!=j)[None],-torch.inf)
                index=weights(z[None],"best")
            selected=index.sum(1)>0
            outcome=(actual*index).sum(1)
            delta=(t[:,:,1]*index).sum(1)
            estimate=(scores*index).sum(1)
            if rule=="best":
                old=[sum(v[k] for v in check) for k in ("applied","fix","harm")]
                now=[int((selected&blind).sum()),int(((outcome>0)&blind).sum()),int(((outcome<0)&blind).sum())]
                if old!=now:
                    print("CPU_VS_GPU",side,key,old,now,file=sys.stderr)
            groups={"all":blind,"low_suburban":scene==2,"low_urban":scene==5,"clean":scene<0}
            if rule=="best":
                ix=(blind&selected).nonzero().flatten()
                for i,ids in enumerate(ix[estimate[ix].argsort()].tensor_split(5)):
                    use=torch.zeros_like(blind)
                    use[ids]=True
                    groups[f"q{i+1}"]=use
            for name,mask in groups.items():
                chosen=mask&selected
                fixed=int((mask&(outcome>0)).sum())
                harmed=int((mask&(outcome<0)).sum())
                all_scores.append(dict(side=side,key=key,rule=rule,group=name,n=int(mask.sum()),
                    applied=int(chosen.sum()),before_off=int((mask&~prior).sum()),
                    chosen_off=int((chosen&~prior).sum()),fix=fixed,harm=harmed,net=fixed-harmed,
                    reverse=int((chosen&(index[:,::4].sum(1)>0)).sum()),
                    estimated_sum=float(estimate[mask].double().sum()),observed_margin_sum=float(delta[mask].double().sum())))
    return all_scores


if __name__=="__main__":
    torch.set_num_threads(2)
    base=Path(sys.argv[1])
    print(json.dumps(run(base,"wisig")+run(base,"lora"),allow_nan=False))
