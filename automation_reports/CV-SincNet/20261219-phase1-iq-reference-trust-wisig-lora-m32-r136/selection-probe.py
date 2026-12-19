"""Six held source views. Clean decisions only. A fresh noise draw is diagnostic."""
import json
import sys
import numpy as np
import torch
import reference_trust_run as r
from reference_trust import Recovery,config,prediction,select,ARMS,group
from margin_transfer import rms
from fit import policy,load
from predict import decide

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
    readers={}
    for lead in ARMS[::4]:
        root=b.RUNS/r.RUN/side/lead
        meta=b.read(root/"frozen.json")
        assert all(meta[k]==v for k,v in r.metadata(side,lead).items())
        model=load(root/"final.pt",Recovery(lead,b.N[side])).eval().requires_grad_(False)
        if lead==ARMS[0]:
            physical=model.experts
        else:
            current=model.experts.state_dict()
            assert all(torch.equal(v,current[k]) for k,v in physical.state_dict().items())
        readers[lead]=model.risk.cuda()
    physical.cuda()
    model.experts=physical
    ref,exact,_=b.get_reader(side)
    watch=r.FrozenStudy("FG04")
    watch.begin_reader(ref)
    rng=torch.Generator(device="cuda").manual_seed(2026123232)
    source=b.source_parent(side)/"R0"
    results=[]
    for view in b.VIEWS[1:]:
        values=np.load(source/(view+".npy"),allow_pickle=False,mmap_mode="r")
        assert values.shape==(300,2 if side=="wisig" else 4,b.N[side])
        hits=[]
        picks=[]
        utilities=[]
        for i in range(0,300,24):
            sl=slice(i,i+24)
            label=decide(ref,exact(clean[sl]),side)
            y,s=b.tensor(values[sl,0]),b.tensor(values[sl,1])
            twin=s+rms(y-s)*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=rng)
            current=[]
            choice=[]
            utility=[]
            for z in (y,twin):
                a,edits,x,d=model.observe(z)
                waves=torch.cat((a[:,None],a[:,None]+edits),1)
                pred=torch.cat([decide(ref,exact(q),side) for q in waves.flatten(0,1).split(72)])
                current.append(pred.view(len(z),7)==label[:,None])
                actions=[]
                scores=[]
                for lead,net in readers.items():
                    score=prediction(net(x,d),config(lead))
                    for key in group(lead):
                        actions.append(select(key,score))
                        scores.append(score[...,0].mean(0))
                choice.append(torch.stack(actions,1))
                utility.append(torch.stack(scores,1))
            hits.append(torch.stack(current,1).cpu())
            picks.append(torch.stack(choice,1).cpu())
            utilities.append(torch.stack(utility,1).cpu())
        hit=torch.cat(hits)
        option=torch.cat(picks)
        effect=torch.cat(utilities)
        idx=torch.arange(300)
        prior,fresh=hit[:,:,0].unbind(1)
        def n(q):
            return int(q.sum())
        missed=~prior
        common=~prior&~fresh
        available=hit[:,0,1:].any(1)
        other=hit[:,1,1:].any(1)
        shared=(hit[:,0,1:]&hit[:,1,1:]).any(1)
        for j,k in enumerate(ARMS):
            act,draw=option[:,:,j].unbind(1)
            full=hit[idx,0,act]
            repeat=hit[idx,1,draw]
            swapped=hit[idx,0,draw]
            on=act>0
            win=missed[:,None]&hit[:,0,1:]
            harm=prior[:,None]&~hit[:,0,1:]
            scores=effect[:,0,j]
            results.append(dict(side=side,scene=view,key=k,n=300,prior=n(prior),fresh_prior=n(fresh),
               possible=n(missed&available),possible_forward=n(missed&hit[:,0,1::2].any(1)),
               possible_reverse=n(missed&hit[:,0,2::2].any(1)),at_risk=n(prior&(~hit[:,0,1:]).any(1)),
               negative_only=n(missed&available&~hit[:,0,1::2].any(1)),
               fatal=n(prior&~available),protected_fatal=n(prior&~available&full),
               forward_only=n(missed&available&~hit[:,0,2::2].any(1)),
               reverse_pick=n(on&(act%2==0)),reverse_fix=n(on&(act%2==0)&full&missed),
               reverse_harm=n(on&(act%2==0)&~full&prior),
               both_miss=n(common),both_possible=n(common&available&other),
               shared_fix=n(common&shared),different_required=n(common&available&other&~shared),
               one_draw_only=n(common&(available^other)),changed_direction=n(act!=draw),
               active=n(on),fix=n(full&missed),harm=n(~full&prior),net=n(full)-n(prior),
               fix_suppressed=n(missed&available&~on),fix_wrong_action=n(missed&available&on&~full),
               fresh_active=n(draw>0),fresh_fix=n(repeat&~fresh),fresh_harm=n(~repeat&fresh),
               fresh_net=n(repeat)-n(fresh),swapped_net=n(swapped)-n(prior),
               score_fix_sum=float(scores[win].sum()),score_fix_n=n(win),
               score_harm_sum=float(scores[harm].sum()),score_harm_n=n(harm)))
    watch.end_reader(ref)
    print(json.dumps(results,allow_nan=False))


if __name__=="__main__":
    policy()
    run(sys.argv[1])
