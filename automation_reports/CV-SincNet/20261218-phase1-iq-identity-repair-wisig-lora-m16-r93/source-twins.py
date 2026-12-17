"""Aggregate only source-U training strata and branch substitution effects. No query access."""
from pathlib import Path
import json
import torch
import sys


def tables(run,side):
    codes=[]
    groups=[]
    effects=[]
    for i in range(4):
        q=torch.load(str(run/side/f"shard{i}.pt"),map_location="cpu",weights_only=True,mmap=True)
        assert q["index"]==i and q["meta"]["side"]==side and q["meta"]["U_label_reads"]==0
        codes.append(q["info"])
        groups.append(q["data"][-1])
        effects.append(q["data"][3])
    info,kind,effect=(torch.cat(x) for x in (codes,groups,effects))
    assert len(info)==40000 and kind.shape==(40000,) and effect.shape==(40000,3)
    assert torch.allclose(effect.mean(1),torch.ones_like(effect[:,0]),atol=1e-5)
    packet,rx,code,scene=info.unbind(1)
    a=torch.where(code<6)[0]
    b=torch.where((code>=18)&(code<24))[0]
    a=a[(packet[a]*25+code[a]).argsort()]
    b=b[(packet[b]*25+code[b]).argsort()]
    assert len(a)==len(b)==9600 and torch.equal(code[a]+18,code[b])
    for col in (packet,rx,scene):
        assert torch.equal(col[a],col[b])
    scenes=("high_suburban","mid_suburban","low_suburban","high_urban","mid_urban","low_urban")
    rows=[]
    for sid,name in [(-1,"six"),*enumerate(scenes)]:
        mask=(scene>=0) if sid<0 else (scene==sid)
        i,j=a[mask[a]],b[mask[b]]
        x,y=kind[i],kind[j]
        u,v=effect[i],effect[j]
        active_u,active_v=u.amax(1)>1.00001,v.amax(1)>1.00001
        both=active_u&active_v
        transition=torch.bincount(4*x+y,minlength=16)
        out=dict(side=side,scene=name,pairs=len(i),
                 same=int((x==y).sum()),change=int((x!=y).sum()),
                 prior_switch=int(((x%2)!=(y%2)).sum()),raw_switch=int(((x//2)!=(y//2)).sum()),
                 protection_switch=int(((x==0)^(y==0)).sum()),
                 protection_to_rescue=int(((x!=0)&(y==0)).sum()),
                 rescue_to_protection=int(((x==0)&(y!=0)).sum()),
                 both_informative=int(both.sum()),
                 informative_once=int((active_u^active_v).sum()),
                 neither_informative=int((~active_u&~active_v).sum()),
                 top_branch_change_both=int(((u.argmax(1)!=v.argmax(1))&both).sum()),
                 mean_abs_weight_change=float((u-v).abs().mean()))
        out.update({"t"+str(d//4)+str(d%4):int(n) for d,n in enumerate(transition)})
        assert out["same"]+out["change"]==len(i)==sum(transition.tolist())
        rows.append(out)
    by_group=[]
    for sid,name in [(-1,"six"),*enumerate(scenes)]:
        mask=(scene>=0) if sid<0 else (scene==sid)
        for index,label in enumerate(("neither","prior_only","raw_only","both")):
            w=effect[mask&(kind==index)]
            active=w.amax(1)>1.00001
            c=torch.bincount(w[active].argmax(1),minlength=3)
            out=dict(side=side,scene=name,teacher_group=label,n=len(w),informative=int(active.sum()))
            for j,branch in enumerate(("seq","time","pa")):
                out[branch+"_weight"]=float(w[:,j].mean()) if len(w) else None
                out[branch+"_highest"]=int(c[j])
            by_group.append(out)
    return rows,by_group


if __name__=="__main__":
    torch.set_num_threads(2)
    run=Path(sys.argv[1])
    data=[tables(run,s) for s in ("wisig","lora")]
    print(json.dumps([data[0][j]+data[1][j] for j in range(2)],allow_nan=False))
