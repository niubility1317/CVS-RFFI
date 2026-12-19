"""Source-only value of measured physical and PAMF distances. Clean references are privileged."""
import json,sys
from pathlib import Path
import torch
torch.set_num_threads(2)
release,run=map(Path,sys.argv[1:3])
sys.path.insert(0,str(release))
import dynamic_replay_run as r

def auc(p,n):
    z=torch.cat((p,n))
    _,idx,count=z.unique(sorted=True,return_inverse=True,return_counts=True)
    rank=count.cumsum(0).double()-(count-1).double()*.5
    return float((rank[idx[:len(p)]].sum()-len(p)*(len(p)+1)/2)/(len(p)*len(n)))

result=[]
for side in ("wisig","lora"):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    bank_scores=[]
    bank_events=[]
    for i in range(24):
        q=torch.load(str(run/side/f"shard{i}.pt"),map_location='cpu',mmap=True,weights_only=True)
        assert q['index']==i and q['meta']==r.metadata(side,'DYN0')
        for _,_,target,_,extra in q['rows']:
            score=torch.cat((extra[...,:16].mean(-1,True),extra[...,16:32].mean(-1,True),
                             extra[...,32:],extra[...,32:].mean(-1,True)),3)
            bank_scores.append(score.flatten(0,1))
            bank_events.append(r.stable.signed(target[...,0].long()).flatten(0,1))
    scores=torch.cat(bank_scores)
    rewards=torch.cat(bank_events)
    assert len(scores)==len(rewards)==648000
    for k,name in enumerate(('time_error','frequency_error','sequence','time_branch','PA','frequency_branch','reference','mean_branches')):
        for kind,sl in [('all',slice(None)),('detail',slice(1,None)),('raw',slice(0,1))]:
            s=scores[:,sl,k]
            x=rewards[:,sl]
            positive=s[x==1]
            negative=s[x==-1]
            a=auc(positive,negative)
            high,idx=s.max(1)
            chosen=x.gather(1,idx[:,None]).flatten()
            active=high>0.
            fix=int(((chosen>0)&active).sum())
            harm=int(((chosen<0)&active).sum())
            result.append(dict(side=side,name=name,kind=kind,observations=len(x),active=int(active.sum()),
               fix=fix,harm=harm,net=fix-harm,opportunities=int((x>0).any(1).sum()),exposed=int((x<0).any(1).sum()),
               gain_vs_harm_auc=a,forced_fix=int((chosen>0).sum()),forced_harm=int((chosen<0).sum())))
print(json.dumps(result,allow_nan=False))
