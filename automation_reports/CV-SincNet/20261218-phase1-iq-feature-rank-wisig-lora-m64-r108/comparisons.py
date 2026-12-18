"""Paired whole-receiver resampling using only completed aggregate scores."""
import json,sys
import numpy as np
from pathlib import Path

r89,r98,r100,r105,r107,r108=map(Path,sys.argv[1:7])
def get(k,side):
    folder=r89 if k=="SFD11" else r98 if k=="AVP14" else r100 if k=="SRK1" else r105 if k.startswith("STC") else r107 if k.startswith("RAC") else r108
    if side=="lora":
        folder=folder.with_name(folder.name+"-scores")
    m=json.loads((folder/side/k/"metrics.json").read_text())
    assert m["arm"]==k and m["side"]==side
    return m["details"]

old=["SFD11","AVP14","SRK1","STC13"]
arms=["AFC"+str(i) for i in range(32)]
pairs=[(a,b) for a in arms for b in old]
old.extend("RAC"+str(i) for i in range(32))
for i,a in enumerate(arms):
    pairs.append((a,"RAC"+str((i//4%2)*4+(2 if i%4==3 else 0))))
    pairs.append((a,"RAC"+str(8+(i//4%2)*4+(2 if i%4==3 else 0))))
    pairs.append((a,"RAC30"))
for g in range(0,32,8):
    for a,b in [(1,0),(2,0),(3,2),(4,5),(6,4),(7,4),(7,6),(4,3)]:
        pairs.append((arms[g+a],arms[g+b]))
for j in range(16):
    pairs.append((arms[j+16],arms[j]))
    k=j%8+16*(j//8)
    pairs.append((arms[k+8],arms[k]))
res={}
for i,s in enumerate(["wisig","lora"]):
    scores={a:get(a,s) for a in arms+old}
    for v in ["six","practical_low_suburban","practical_low_urban","clean"]:
        rx=sorted(scores["AVP14"][v]["rx"])
        n=len(rx)
        d=np.random.default_rng(2026122502+i).integers(n,size=(20000,n))
        stats={}
        for a,m in scores.items():
            p=m[v]["rx"]
            assert sorted(p)==rx
            sizes=np.array([p[r]["restored"]["n"] for r in rx])
            correct=np.array([p[r]["restored"]["correct"] for r in rx])
            if not stats:
                counts=sizes
            assert np.array_equal(counts,sizes)
            stats[a]=correct
        den=counts[d].sum(1)
        for a,b in pairs:
            net=stats[a]-stats[b]
            res.setdefault((a,b,v),{})[s]=(net.sum()*100/counts.sum(),net[d].sum(1)*100/den)
rows=[]
for (a,b,v),result in res.items():
    x,y=result["wisig"],result["lora"]
    result["equal"]=((x[0]+y[0])/2,(x[1]+y[1])/2)
    for s,(value,sims) in result.items():
        lo,hi=np.quantile(sims,[.025,.975])
        rows.append(dict(a=a,b=b,scene=v,side=s,delta=value,lower=lo,upper=hi))
print(json.dumps(rows,allow_nan=False))