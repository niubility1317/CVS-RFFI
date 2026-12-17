"""Analyze measured source outcomes only. No fitting, model loading, target data or prediction."""
import sys,json,os
from pathlib import Path
import torch
torch.set_num_threads(2)
release,run=sys.argv[1:3]
os.chdir(release)
sys.path.insert(0,release)
from sample_field_run import paired_order
out=[]
for side in ("wisig","lora"):
    gen=torch.Generator().manual_seed(2026123113)
    # The actual first epoch schedule. Each fold excludes its held-out receiver.
    counts=torch.zeros(2,61,dtype=torch.float64)
    slopes=torch.zeros(2,2,61,dtype=torch.float64)
    masses=torch.zeros(2,3,dtype=torch.float64)
    for j in torch.randperm(8,generator=gen).tolist():
        q=torch.load(str(Path(run)/side/f"shard{j}.pt"),mmap=True,map_location="cpu",weights_only=True)
        assert q["index"]==j and q["meta"]["side"]==side
        _,t,info,prior,label=q["data"]
        idx=paired_order(info,gen)
        assert torch.equal(idx.flatten().sort().values,torch.arange(10000))
        event=t[idx,:,0]
        signed=(event==1).float()-(event==2).float()
        gains=torch.nn.functional.pad(signed,(1,0))
        rx=info[idx,1]
        safe=prior[idx]
        cls=label[idx]
        assert not ((event==1)&safe[:,:,None]).any() and not ((event==2)&~safe[:,:,None]).any()
        best=gains==gains.amax(2,True)
        active=~best.all(2)
        mask=(torch.arange(5)[None,:,None]!=rx[:,None])&active[:,None]
        relation=(cls[:,:,None]==cls[:,None])&(safe[:,:,None]==safe[:,None])
        pop=mask.float()@relation.float()
        wt=mask.float()/pop.clamp_min(1.)
        wt=wt/wt.sum(2,True).clamp_min(1.)
        # Negative per-score derivative at equal scores, before the common temperature factor.
        # Positive means the loss encourages increasing that action's score.
        logmass=best.float()/best.sum(2,True)-1./61
        expected=(gains-gains.mean(2,True))/61
        for i in range(2):
            ids=(safe==bool(i))&active
            weights=wt.mean(1)*ids
            masses[i,0]+=ids.sum()
            masses[i,1]+=weights.double().sum()
            masses[i,2]+=(weights*(1-best.float().mean(2))).double().sum()
            counts[i]+=(gains.abs()*ids[:,:,None]).double().sum((0,1))
            for m,values in enumerate((logmass,expected)):
                slopes[m,i]+=(values*weights[:,:,None]).double().sum((0,1))
    assert torch.allclose(slopes.sum(2),torch.zeros(2,2,dtype=torch.float64),atol=1e-4)
    for idx in range(61):
        kind=("keep" if idx==0 else "old" if idx<=20 else ["reverse","half","full","double","probability"][(idx-21)%5])
        out.append(dict(side=side,index=idx,kind=kind,fix=int(counts[0,idx]),harm=int(counts[1,idx]),
              active_fix=int(masses[0,0]),active_harm=int(masses[1,0]),
              weight_fix=float(masses[0,1]/800),weight_harm=float(masses[1,1]/800),
              pull_fix=float(masses[0,2]/800),pull_harm=float(masses[1,2]/800),
              grad_fix=float(slopes[0,0,idx]/800),grad_harm=float(slopes[0,1,idx]/800),
              linear_fix=float(slopes[1,0,idx]/800),linear_harm=float(slopes[1,1,idx]/800)))
print(json.dumps(out,allow_nan=False))