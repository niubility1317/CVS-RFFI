"""Summarize measured action outcomes on calibration source U only, after measurement."""
import sys
import json
from pathlib import Path
import torch


def extract(root,side):
    labels=[]
    ids=[]
    baseline=[]
    for i in range(8):
        q=torch.load(str(root/side/f"shard{i}.pt"),weights_only=True,map_location="cpu",mmap=True)
        assert q["index"]==i and q["meta"]["side"]==side and q["meta"]["target_reads"]==0
        _,t,index,prior=q["data"]
        labels.append(t[:,:,0].long())
        ids.append(index)
        baseline.append(prior)
    t,info,prior=map(torch.cat,(labels,ids,baseline))
    assert len(t)==80000 and t.shape[1]==20
    assert not (t[prior]==1).any() and not (t[~prior]==2).any()
    packet,rx,code,scene=info.unbind(1)
    a=torch.where(code<6)[0]
    b=torch.where((code>=18)&(code<24))[0]
    a=a[(packet[a]*25+code[a]).argsort()]
    b=b[(packet[b]*25+code[b]).argsort()]
    assert len(a)==len(b)==19200 and torch.equal(code[a]+18,code[b])
    assert all(torch.equal(v[a],v[b]) for v in (rx,packet,scene))
    outcomes=[]
    for j,name in enumerate(["clean","high_suburban","mid_suburban","low_suburban","high_urban","mid_urban","low_urban","six"]):
        valid=scene==j-1 if j<7 else scene>=0
        mask=valid[a]
        left,right=t[a[mask]],t[b[mask]]
        loc=t[valid]
        fix=loc==1
        harm=loc==2
        pos=fix.view(-1,5,4)[:,:,1:].flatten(1).any(1)
        neg=fix[:,::4].any(1)
        q1,q2=(left==1).any(1),(right==1).any(1)
        overlap=((left==1)&(right==1)).any(1)
        base=prior[valid]
        count=lambda x:int(x.sum())
        row=dict(side=side,scene=name,n=len(loc),mismatch=count(~base),possible=count(pos|neg),
                 at_risk=count(harm.any(1)),only_reverse=count(neg&~pos),only_positive=count(pos&~neg),
                 both_signs=count(pos&neg),mixed_only=count(fix[:,16:].any(1)&~fix[:,:16].any(1)),
                 pairs=len(left),either=count(q1|q2),only_one=count(q1^q2),both=count(q1&q2),
                 shared=count(overlap),disjoint=count(q1&q2&~overlap),
                 one_helps_other_hurts=count((((left==1)&(right==2))|((left==2)&(right==1))).any(1)))
        for i in range(20):
            row["fix_"+str(i)]=count(fix[:,i])
            row["harm_"+str(i)]=count(harm[:,i])
        outcomes.append(row)
    return outcomes


if __name__=="__main__":
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    print(json.dumps(extract(root,"wisig")+extract(root,"lora")))
