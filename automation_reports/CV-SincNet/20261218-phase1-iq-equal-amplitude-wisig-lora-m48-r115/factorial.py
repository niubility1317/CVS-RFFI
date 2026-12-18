"""Factorial direction and length effects on the same receiver draws. Averages retain pairing."""
import json,sys
import numpy as np
from pathlib import Path

r89,r98,r100,r105,r107,r110,r111,r113,r114,r115=map(Path,sys.argv[1:11])
def get(k,side):
    folder=r89 if k=="SFD11" else r98 if k=="AVP14" else r100 if k=="SRK1" else r105 if k.startswith("STC") else r107 if k.startswith("RAC") else r110 if k.startswith("DHP") else r111 if k.startswith("RBG") else r113 if k.startswith("CPR") else r114 if k.startswith("NDT") else r115
    if side=="lora":
        folder=folder.with_name(folder.name+"-scores")
    m=json.loads((folder/side/k/"metrics.json").read_text())
    assert m["arm"]==k and m["side"]==side
    return m["details"]

old=["SFD11","AVP14","SRK1","RAC10","RAC30","DHP20","DHP22","DHP40","RBG20","RBG28","RBG47","CPR7","CPR10","CPR13","CPR19","CPR22"]+["NDT"+str(i) for i in [2,3,8,9,14,15,20,21]]
arms=["EQA"+str(i) for i in range(24)]
pairs=[(a,b) for j,a in enumerate(arms) for b in old+arms[:j]]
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
        sums={}
        for start in range(0,24,6):
            a=stats["NDT"+str(start+2)]
            b=stats["NDT"+str(start+3)]
            c=stats["EQA"+str(start)]
            e=stats["EQA"+str(start+1)]
            terms=dict(direction_at_single=e-a,direction_at_blend=b-c,
                       amplitude_on_single=c-a,amplitude_on_blend=b-e,
                       direction=(e-a+b-c)*.5,amplitude=(c-a+b-e)*.5,
                       interaction=(b-c)-(e-a),joint=b-a)
            for offset,key in enumerate(["equal","rotate","time","freq"],2):
                terms[key]=stats["EQA"+str(start+offset)]-b
            for key,net in terms.items():
                sums[key]=sums.get(key,0)+net/4
                res.setdefault((str(start),key,v),{})[s]=(net.sum()*100/counts.sum(),net[d].sum(1)*100/den)
        for key,net in sums.items():
            res.setdefault(("avg",key,v),{})[s]=(net.sum()*100/counts.sum(),net[d].sum(1)*100/den)
rows=[]
for (a,b,v),result in res.items():
    x,y=result["wisig"],result["lora"]
    result["equal"]=((x[0]+y[0])/2,(x[1]+y[1])/2)
    for s,(value,sims) in result.items():
        lo,hi=np.quantile(sims,[.025,.975])
        rows.append(dict(group=a,effect=b,scene=v,side=s,delta=value,lower=lo,upper=hi))
print(json.dumps(rows,allow_nan=False))