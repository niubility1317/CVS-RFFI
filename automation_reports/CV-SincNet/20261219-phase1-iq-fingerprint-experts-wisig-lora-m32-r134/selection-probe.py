"""After-freeze readouts for held U, using no TX labels or target packets."""
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F
import fingerprint_experts_run as r
from fingerprint_experts import Recovery,select,render_pair,rms,ARMS,group
from fingerprint_preserve import FrozenReadout,SEQ,PA
from fit import policy,load

b=r.b


@torch.no_grad()
def run(side):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    ids=b.held_ids(side)
    assert len(ids)==len(np.unique(ids))==300
    clean=b.tensor(b.roles(side,"U_s")[0][ids])
    clean=clean/rms(clean)
    experts={}
    for lead in ARMS[::4]:
        root=b.RUNS/r.RUN/side/lead
        meta=b.read(root/"frozen.json")
        assert all(meta[k]==v for k,v in r.metadata(side,lead).items())
        model=load(root/"final.pt",Recovery(lead,b.N[side])).eval().requires_grad_(False)
        if lead==ARMS[0]:
            physical=model.parent
        else:
            current=model.parent.state_dict()
            assert all(torch.equal(v,current[k]) for k,v in physical.state_dict().items())
        experts[lead]=model.editor.cuda()
    physical.cuda()
    ref,exact,_=b.get_reader(side)
    watch=r.FrozenStudy("FG04")
    watch.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    rng=torch.Generator(device="cuda").manual_seed(2026123232)
    source=b.source_parent(side)/"R0"
    results=[]
    for view in b.VIEWS[1:]:
        values=np.load(source/(view+".npy"),allow_pickle=False,mmap_mode="r")
        assert values.shape==(300,2 if side=="wisig" else 4,b.N[side])
        records={k:[] for k in experts}
        for i in range(0,300,24):
            sl=slice(i,i+24)
            teacher,clean_h,clean_f,*_=reader(exact(clean[sl]))
            label=teacher.argmax(1)
            y,s=b.tensor(values[sl,0]),b.tensor(values[sl,1])
            twin=s+rms(y-s)*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=rng)
            def measure(waves):
                n,k=waves.shape[:2]
                logits,joint,h,*_=reader(exact(waves.flatten(0,1)))
                hit=(logits.argmax(1).reshape(n,k)==label[:,None]).float()
                joint_err=1.-F.cosine_similarity(joint.reshape(n,k,-1),clean_h[:,None],dim=-1)
                layers=h[:,:,[SEQ,PA]].reshape(n,k,-1,2,160)
                branch=1.-F.cosine_similarity(layers,clean_f[:,None,:,[SEQ,PA]],dim=-1).mean(2)
                return torch.cat((hit[:,:,None],joint_err[:,:,None],branch),2)
            for z in (y,twin):
                a,c=render_pair(*physical.proposals(z))
                base=measure(a[:,None])
                for lead,net in experts.items():
                    edits,scores,_=net(z,a,c)
                    response=torch.cat((base,measure(a[:,None]+edits)),1)
                    actions=torch.stack([select(key,scores) for key in group(lead)],1)
                    records[lead].append(torch.cat((response,actions[:,:,None]),2).cpu())
        for lead,panels in records.items():
            original=torch.cat(panels[::2])
            repeat=torch.cat(panels[1::2])
            assert original.shape==repeat.shape==(300,4,5) and original.isfinite().all() and repeat.isfinite().all()
            hit=original[:,:,0].bool()
            fresh=repeat[:,:,0].bool()
            prior=hit[:,0]
            missed=~prior
            possible=hit[:,1:].any(1)
            available=fresh[:,1:].any(1)
            common=missed&~fresh[:,0]
            shared=(hit[:,1:]&fresh[:,1:]).any(1)
            row=torch.arange(300)
            def n(v):
                return int(v.sum())
            for j,k in enumerate(group(lead)):
                idx=original[:,j,4].long()
                draw=repeat[:,j,4].long()
                full=hit[row,idx]
                again=fresh[row,draw]
                swap=hit[row,draw]
                metrics={}
                for h,col in enumerate(("joint","sequence","PA"),1):
                    metrics[col+"_base"]=float(original[:,0,h].mean())
                    metrics[col+"_edited"]=float(original[row,idx,h].mean())
                    metrics[col+"_fresh"]=float(repeat[row,draw,h].mean())
                result=dict(side=side,key=k,scene=view,n=300,prior=n(prior),fresh_prior=n(fresh[:,0]),
                     possible=n(missed&possible),at_risk=n(prior&(~hit[:,1:]).any(1)),
                     only_temporal=n(missed&hit[:,1]&~hit[:,2]&~hit[:,3]),
                     only_nonlinear=n(missed&~hit[:,1]&hit[:,2]&~hit[:,3]),
                     only_joint=n(missed&~hit[:,1]&~hit[:,2]&hit[:,3]),
                     joint_drops_single=n(missed&(hit[:,1]|hit[:,2])&~hit[:,3]),
                     both_miss=n(common),both_possible=n(common&possible&available),
                     shared_fix=n(common&shared),different_required=n(common&possible&available&~shared),
                     one_draw_only=n(common&(possible^available)),changed_direction=n(idx!=draw),
                     active=n(idx>0),fix=n(missed&full),harm=n(prior&~full),net=n(full)-n(prior),
                     fix_suppressed=n(missed&possible&(idx==0)),fix_wrong_action=n(missed&possible&(idx>0)&~full),
                     fresh_active=n(draw>0),fresh_fix=n(again&~fresh[:,0]),fresh_harm=n(~again&fresh[:,0]),
                     fresh_net=n(again)-n(fresh[:,0]),swapped_net=n(swap)-n(prior),**metrics)
                results.append(result)
    reader.close()
    watch.end_reader(ref)
    print(json.dumps(results,allow_nan=False))


if __name__=="__main__":
    policy()
    run(sys.argv[1])
