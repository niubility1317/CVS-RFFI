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
        actual={rule:hit[index,ix] for rule,ix in picks.items()}
        j=actual["joint"]
        add=actual["add"]
        r=actual["relative"]
        chosen=picks['joint']
        valid=(chosen!=0)
        measured=noise[:,:,0].tanh()
        est=measured[left]-measured[right]
        def pair_count(arr):
            out=torch.zeros(n)
            out[left]=arr.float().sum(1)
            return out
        fields=dict(n=torch.ones(n),missed=~z,control_missed=~control,
                    reachable=~z&hit.any(1),time=~z&t.any(1),freq=~z&f.any(1),
                    only_joint=only,only_joint_hit=only&j,joint_gain_chance=opposite,
                    joint_harm_chance=harmed,axis_fixed=~z&add,axis_lost=z&~add,
                    joint_fixed=~z&j,joint_lost=z&~j,
                    relative_fixed=~control&r,relative_lost=control&~r,
                    pure_joint_new=~z&j&~t[index,chosen]&~f[index,chosen],
                    pure_joint_lost=z&~j&t[index,chosen]&f[index,chosen],
                    active=valid,zero_error=effect.square().mean(1),
                    estimate_error=(measured-effect).square().mean(1),
                    paired_nonzero=pair_count(true!=0),paired_agree=pair_count(true*est>0),
                    paired_zero=pair_count(true.square()),paired_error=pair_count((true-est).square()))
        for name in ("time","consistent","time_control","agreement"):
            fields[name+"_gain"]=~control&actual[name]
            fields[name+"_harm"]=control&~actual[name]
        for i in (1,2,3,4,5,6,7):
            delta=logits[...,4+i].tanh()-(32.*(obs[...,1+i]-obs[:,:1,1+i])).tanh()
            fields['f'+str(i)+'_error']=delta.square().mean(1)
        for scene in range(-1,7):
            keep=info[:,3]==scene if scene!=6 else info[:,3]>=0
            row={k:float(a[keep].double().sum()) for k,a in fields.items()}
            rows.append(dict(side=side,lead=key,scene=scene,**row))
print(json.dumps(rows))
