"""Frozen source-only held-receiver evaluation of actual and axis-composed effects."""
import json,sys,os
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"]=""
sys.path.insert(0,sys.argv[1])
import torch
import group_protection_run as run
m=run.m
torch.set_num_threads(2)
torch.set_grad_enabled(False)
rows=[]
for side in ('lora','wisig'):
    if side=='wisig':
        import rx_run
        rx_run.bind()
    data,counts=run.old.bank(side)
    x,obs,info,stable,ref=data
    n=len(x)
    index=torch.arange(n)
    rx=info[:,1]
    hit=obs[:,:,0].bool()
    z=hit[:,0]
    control=hit[index,ref]
    t=hit[:,m.TIME]
    f=hit[:,m.FREQ]
    only=(~z&~t.any(1)&~f.any(1)&hit.any(1))
    opposite=(~z&((~t&~f)&hit).any(1))
    harmed=(z&((t&f)&~hit).any(1))
    effect=obs[:,:,0]-stable[:,:,0]
    pairs=run.paired_order(info,torch.Generator().manual_seed(333))
    left=pairs[:,:24].flatten()
    right=pairs[:,24:48].flatten()
    assert torch.equal(info[left]+torch.tensor([0,0,18,0]),info[right])
    true=effect[left]-effect[right]
    for key in run.ARMS[::8]:
        p=run.b.RUNS/run.RUN/side/key
        meta=run.b.read(p/"frozen.json")
        assert all(meta[k]==v for k,v in run.metadata(side,key).items())
        q=torch.load(str(p/'final.pt'),map_location='cpu',mmap=True,weights_only=True)
        net=m.Surface().eval()
        net.load_state_dict({k[5:]:v for k,v in q.items() if k.startswith('head.')},strict=True)
        logits,noise=(torch.cat(v,1)[rx,index] for v in zip(*(net(t) for t in x.split(256)),strict=True))
        utility=torch.stack((m.local.nd.expected(logits)[0],m.local.nd.expected(logits[...,2:])[0]),-1)
        assert utility.isfinite().all() and noise.isfinite().all()
        picks={rule:m.decision(rule,utility[None],ref).argmax(1) for rule in m.RULES[:-1]}
        picks.update({rule:run.projected(utility[None],ref,rule).argmax(1) for rule in ("consistent","time_control","agreement")})
        for slot,rule in [(0,'time'),(3,'joint'),(4,'relative'),(5,'consistent'),(6,'time_control'),(7,'agreement')]:
            choice=picks[rule]
            l,r=hit[left],hit[right]
            independent=l.any(1).long()+r.any(1).long()
            shared=(l.long()+r.long()).amax(1)
            different=choice[left]!=choice[right]
            same_out=hit[left,choice[left]].long()+hit[right,choice[right]].long()
            sent=hit[left,choice[right]].long()+hit[right,choice[left]].long()
            fixed=control[left].long()+control[right].long()
            assert (independent>=shared).all() and (independent>=same_out).all()
            assert (same_out[~different]==sent[~different]).all()
            for v in range(7):
                valid=(info[left,3]==v) if v<6 else torch.ones_like(left,dtype=torch.bool)
                stats=dict(pairs=torch.ones_like(left),different=different,control=fixed,
                           own=same_out,exchanged=sent,extra=same_out-sent,
                           wins=(same_out-sent).relu(),losses=(sent-same_out).relu(),
                           per_observation=independent,same_action=shared,exclusive=independent-shared,
                           joint_required_won=(independent>shared)&(same_out>shared),
                           avoidable=independent-same_out)
                row={name:int(val[valid].sum()) for name,val in stats.items()}
                rows.append(dict(side=side,key=run.ARMS[run.ARMS.index(key)+slot],rule=rule,scene=v,**row))
print(json.dumps(rows))
