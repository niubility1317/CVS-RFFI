"""Aggregate existing frozen metric counts only. Requires r98/r99/r100/r101 paths."""
import numpy as np
import json, sys
from pathlib import Path
r98,r99,r100,r101=map(Path,sys.argv[1:5])
comparisons=[("SRK"+str(i),"AVP14") for i in range(16)]
comparisons.extend(("SRK"+str(i+4),"SRK"+str(i)) for i in range(12))
comparisons.extend(("SRK"+str(i+j),"SRK"+str(i)) for i in (0,4,8,12) for j in (1,2,3))
def get(side,key):
    extra=key.endswith(("B","C"))
    path=(r99 if extra else r98) if key.startswith("AVP") else (r101 if extra else r100)
    if side=="lora":
        path=path.with_name(path.name+"-scores")
    report=json.loads((path/side/key/"metrics.json").read_text())
    assert report["arm"]==key and report["side"]==side
    return report["details"]
def estimates(ds,k,view,axis):
    keys= [k,k+"B",k+"C"]
    levels=sorted(ds[keys[0]][view][axis])
    ids=[ds[key][view][axis] for key in keys]
    assert all(sorted(q)==levels for q in ids)
    sizes=[np.array([q[name]["restored"]["n"] for name in levels]) for q in ids]
    assert all(np.array_equal(v,sizes[0]) for v in sizes)
    correct=np.array([[q[name]["restored"]["correct"] for name in levels] for q in ids])
    return levels,sizes[0],correct.mean(0)
intervals={}
groups=[]
for side in ("wisig","lora"):
    keys=["AVP14"+s for s in ("","B","C")]+["SRK"+str(i)+s for i in range(16) for s in ("","B","C")]
    ds={k:get(side,k) for k in keys}
    n=len(ds["AVP14"]["six"]["rx"])
    draws=np.random.default_rng(2026123110+int(side=="lora")).integers(n,size=(20000,n))
    for a,b in comparisons:
        for v in ("six","clean","practical_low_suburban","practical_low_urban"):
            for axis in (["rx","day","tx"] if side=="wisig" else ["rx","tx"]):
                la,na,ca=estimates(ds,a,v,axis)
                lb,nb,cb=estimates(ds,b,v,axis)
                assert la==lb and np.array_equal(na,nb)
                net=ca-cb
                if axis=="rx":
                    boot=net[draws].sum(1)*100/na[draws].sum(1)
                    intervals.setdefault((a,b,v),{})[side]=(100*net.sum()/na.sum(),boot)
                if b=="AVP14" or (a,b) in [("SRK1","SRK0"),("SRK8","SRK4"),("SRK3","SRK1")]:
                    for name,count,gain in zip(la,na,net):
                        groups.append(dict(side=side,a=a,b=b,scene=v,axis=axis,level=name,n=int(count),mean_net=float(gain),delta_pp=100*gain/count))
rows=[]
for (a,b,v),values in intervals.items():
    w,l=values["wisig"],values["lora"]
    values["equal"]=((w[0]+l[0])/2,(w[1]+l[1])/2)
    for side,(delta,boot) in values.items():
        low,high=np.quantile(boot,[.025,.975])
        rows.append(dict(a=a,b=b,scene=v,side=side,delta=delta,lower=low,upper=high))
print(json.dumps([rows,groups],allow_nan=False))
