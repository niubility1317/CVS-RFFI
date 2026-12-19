"""Source-only branch interventions on 300 unused packets. No target data or TX labels."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from torch.nn import functional as F
import detail_residual_run as r
from detail_residual import Recovery,render_pair
from fingerprint_preserve import FrozenReadout,margin,SEQ,TIME,PA,RESPONSE,TF
from fit import load,policy
from sample_field import rms

b=r.b
BRANCHES=(("sequence",SEQ),("time",TIME),("PA",PA),("response",RESPONSE),("TF",TF))


@torch.no_grad()
def run(side):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    source=b.source_parent(side)/"R0"
    ids=b.held_ids(side)
    assert len(ids)==len(np.unique(ids))==300
    x=b.tensor(b.roles(side,"U_s")[0][ids])
    x=x/rms(x)
    editors={}
    for i in (0,4,8,12):
        key="LDR"+str(i)
        root=b.RUNS/r.RUN/side/key
        meta=b.read(root/"frozen.json")
        assert all(meta[k]==v for k,v in r.metadata(side,key).items())
        model=load(root/"final.pt",Recovery(key,b.N[side])).eval().requires_grad_(False)
        if i==0:
            physical=model.parent
        else:
            current=model.parent.state_dict()
            assert all(torch.equal(v,current[k]) for k,v in physical.state_dict().items())
        editors["LDR"+str(i+2)]=model.editor.cuda()
    physical.cuda()
    ref,exact,_=b.get_reader(side)
    watch=r.FrozenStudy("FG04")
    watch.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    total=[]
    for view in b.VIEWS[1:]:
        arr=np.load(source/(view+".npy"),mmap_mode="r",allow_pickle=False)
        assert arr.shape==(300,2 if side=="wisig" else 4,b.N[side])
        records={}
        for start in range(0,len(x),24):
            ix=slice(start,start+24)
            y=b.tensor(arr[ix,0])
            clean=reader(exact(x[ix]))
            lab=clean[0].argmax(1)
            a,c=render_pair(*physical.proposals(y))
            waves={"PDV4":a,"NRW25":c}
            waves.update({key:a+net(y,a,c)[0] for key,net in editors.items()})
            for key,w in waves.items():
                cur=reader(exact(w))
                hit=cur[0].argmax(1)==lab
                assert torch.equal(reader.r.classify_features(cur[1]).argmax(1),cur[0].argmax(1))
                dist=1.-F.cosine_similarity(cur[1],clean[1],dim=1)
                z=[hit,margin(cur[0],lab),dist]
                for name,k in BRANCHES:
                    swap=reader.substitute(cur,clean,k)
                    reverse=reader.substitute(clean,cur,k)
                    corrected=swap.argmax(1)==lab
                    dist=1.-F.cosine_similarity(cur[2][:,:,k],clean[2][:,:,k],dim=2).mean(1)
                    z.extend([~hit&corrected,hit&~corrected,reverse.argmax(1)!=lab,dist])
                records.setdefault(key,[]).append(torch.stack(z,1).cpu())
        for key,parts in records.items():
            z=torch.cat(parts).double()
            assert z.isfinite().all() and len(z)==300
            for j,(name,_) in enumerate(BRANCHES):
                fix,harm,reverse,dist=z[:,3+4*j:7+4*j].sum(0).tolist()
                total.append(dict(side=side,key=key,scene=view,layer=name,n=len(z),agree=int(z[:,0].sum()),
                                  margin=float(z[:,1].mean()),joint_distance=float(z[:,2].mean()),
                                  forward_fix=int(fix),forward_harm=int(harm),net=int(fix-harm),
                                  reverse_lost=int(reverse),feature_distance=dist/len(z)))
    reader.close()
    watch.end_reader(ref)
    print(json.dumps(total,allow_nan=False))


if __name__=="__main__":
    policy()
    run(sys.argv[1])
