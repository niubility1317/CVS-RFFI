"""Compare within-draw, one other noise and across-noise mean action teachers on source packets."""
import json,sys
from pathlib import Path
import torch
torch.set_num_threads(2)
release,run=map(Path,sys.argv[1:3])
sys.path.insert(0,str(release))
import dynamic_replay_run as r

result=[]
for side in ("wisig","lora"):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    measurements=[]
    for j in range(8):
        ids=r.source(side,j)[1]
        rows=[]
        for i in (j,j+8,j+16):
            q=torch.load(str(run/side/f"shard{i}.pt"),map_location="cpu",mmap=True,weights_only=True)
            assert torch.equal(ids,q['ids']) and q['index']==i and q['meta']==r.metadata(side,"DYN0")
            for _,_,target,_,extra in q["rows"]:
                values=r.stable.signed(target[...,0].long()).float()
                x=torch.stack((extra[...,32],extra[...,32:].mean(3),extra[...,:16].mean(3),
                               target[...,1],target[...,2],target[...,3],values),3)
                rows.append(x)
        measurements.append(torch.stack(rows))
    t=torch.cat(measurements,2)
    assert t.shape==(15,2,21600,6,7)
    outcomes=t[...,-1].long()
    for pos,name in enumerate(("sequence","mean_branches","time_error","margin","confidence","joint","event")):
        own=t[...,pos]
        for method,v in [('same_draw',own),('other_draw',own.flip(1)),
                          ('opposite_mean',own.flip(1).mean(0,True).expand_as(own))]:
            val,idx=v.max(-1)
            chosen=outcomes.gather(-1,idx[...,None]).squeeze(-1)
            active=val>0
            fix=(chosen>0)&active
            harm=(chosen<0)&active
            net=fix.long()-harm.long()
            result.append(dict(side=side,name=name,method=method,observations=chosen.numel(),active=int(active.sum()),
                               fix=int(fix.sum()),harm=int(harm.sum()),net=int(net.sum()),
                               first=int(net[:,0].sum()),second=int(net[:,1].sum())))
print(json.dumps(result))
