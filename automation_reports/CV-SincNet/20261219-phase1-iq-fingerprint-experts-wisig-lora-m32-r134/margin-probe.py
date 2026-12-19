"""Check branch alignment versus the decision margin on held U. No test reads."""
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F
import fingerprint_experts_run as r
from fingerprint_experts import Recovery,select,render_pair,rms,ARMS,group
from fingerprint_preserve import FrozenReadout,SEQ,PA,margin
from fit import policy,load
b=r.b


@torch.no_grad()
def assess(side):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    base=b.RUNS/r.RUN/side/"FPE12"
    meta=b.read(base/"frozen.json")
    assert all(meta[k]==v for k,v in r.metadata(side,"FPE12").items())
    net=load(base/"final.pt",Recovery("FPE12",b.N[side])).eval().requires_grad_(False).cuda()
    ids=b.held_ids(side)
    assert len(ids)==len(np.unique(ids))==300
    clean=b.tensor(b.roles(side,"U_s")[0][ids])
    clean=clean/rms(clean)
    ref,exact,_=b.get_reader(side)
    watch=r.FrozenStudy("FG04")
    watch.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    out=[]
    for scene in b.VIEWS[1:]:
        signals=np.load(b.source_parent(side)/"R0"/(scene+".npy"),allow_pickle=False,mmap_mode="r")
        assert signals.shape==(300,2 if side=="wisig" else 4,b.N[side])
        metrics=[]
        for i in range(0,300,24):
            sl=slice(i,i+24)
            y=b.tensor(signals[sl,0])
            teacher,clean_h,clean_f,*_=reader(exact(clean[sl]))
            label=teacher.argmax(1)
            a,edits,scores=net.proposals(y)
            def measure(w):
                n,k=w.shape[:2]
                logits,h,feat,*_=reader(exact(w.flatten(0,1)))
                z=label.repeat_interleave(k)
                hit=(logits.argmax(1)==z).float().reshape(n,k)
                gap=margin(logits,z).reshape(n,k)
                closeness=F.cosine_similarity(h.reshape(n,k,-1),clean_h[:,None],dim=-1)
                layers=feat[:,:,[SEQ,PA]].reshape(n,k,-1,2,160)
                similar=F.cosine_similarity(layers,clean_f[:,None,:,[SEQ,PA]],dim=-1).mean(2)
                return torch.cat((hit[:,:,None],gap[:,:,None],closeness[:,:,None],similar),2)
            rows=torch.cat((measure(a[:,None]),measure(a[:,None]+edits)),1)
            selected=select("FPE14",scores)
            # The reference label is used below only in source-side diagnostics.
            rank=scores[:,:3].argmax(1)+1
            choices=torch.stack((torch.zeros_like(selected),torch.ones_like(selected),
                                  torch.full_like(selected,2),selected,torch.full_like(selected,3),
                                  rank,rows[:,:,2].argmax(1),rows[:,:,3].argmax(1),
                                  rows[:,:,4].argmax(1),rows[:,:,3:].mean(2).argmax(1),
                                  rows[:,:,1].argmax(1)),1)
            metrics.append(rows[torch.arange(len(y),device=y.device)[:,None],choices].cpu())
        v=torch.cat(metrics)
        assert v.shape==(300,11,5) and v.isfinite().all()
        hit,gap,sim,seq,pa=v[:,0].unbind(1)
        prior=hit.bool()
        for j,name in enumerate(("FPE12","FPE13","FPE14","FPE15","force_rank","best_joint",
                                  "best_sequence","best_PA","best_sequence_PA","best_margin"),1):
            now,m,h,f,g=v[:,j].unbind(1)
            ok=now.bool()
            both=(f>seq)&(g>pa)
            up=m>gap
            down=m<gap
            smaller=h>sim
            n=lambda mask:int(mask.sum())
            out.append(dict(side=side,scene=scene,criterion=name,n=len(v),base=n(prior),
                fix=n(ok&~prior),harm=n(~ok&prior),net=n(ok)-n(prior),
                gap_up=n(up),gap_down=n(down),joint_closer=n(smaller),
                closer_gap_down=n(smaller&down),both_closer=n(both),
                both_closer_gap_down=n(both&down),lost_while_closer=n(smaller&prior&~ok),
                lost_while_both_closer=n(both&prior&~ok),
                mean_margin_change=float((m-gap).mean()),mean_joint_cosine_change=float((h-sim).mean())))
    reader.close()
    watch.end_reader(ref)
    print(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    policy()
    assess(sys.argv[1])
