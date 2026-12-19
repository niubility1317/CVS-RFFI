"""Paired whole-receiver resampling using only completed aggregate scores."""
import json,sys
import numpy as np
from pathlib import Path

r89,r98,r100,r105,r107,r110,r111,r113,r114,r115,r117,r118,r120,r122,r123,r126,r127,r128,r130,r131,r132,r133,r134,r135,r136,r137,r138,r139,r140,r141,r142=map(Path,sys.argv[1:32])
def get(k,side):
    folder=r89 if k=="SFD11" else r98 if k=="AVP14" else r100 if k=="SRK1" else r105 if k.startswith("STC") else r107 if k.startswith("RAC") else r110 if k.startswith("DHP") else r111 if k.startswith("RBG") else r113 if k.startswith("CPR") else r114 if k.startswith("NDT") else r115 if k.startswith("EQA") else r117 if k.startswith("SIR") else r118 if k.startswith("PRR") else r120 if k.startswith("JFR") else r122 if k.startswith("GPR") else r123 if k.startswith("TWP") else r126 if k.startswith("SWC") else r127 if k.startswith("AST") else r128 if k.startswith("PDV") else r130 if k.startswith("NRW") else r131 if k.startswith("BCL") else r132 if k.startswith("LDR") else r133 if k.startswith("EDR") else r134 if k.startswith("FPE") else r135 if k.startswith("MTR") else r136 if k.startswith("RLT") else r137 if k.startswith("RWR") else r138 if k.startswith("JOC") else r139 if k.startswith("DYN") else r140 if k.startswith("DTS") else r141 if k.startswith("SCW") else r142
    if side=="lora":
        folder=folder.with_name(folder.name+"-scores")
    m=json.loads((folder/side/k/"metrics.json").read_text())
    assert m["arm"]==k and m["side"]==side
    return m["details"]

old=['AVP14','SRK1','SIR1','GPR22','TWP16','TWP24','TWP31','SWC16']+['AST'+str(i) for i in range(16,24)]+['PDV'+str(i) for i in range(32)]
old+=['NRW'+str(i) for i in range(32)]
old+=['BCL'+str(i) for i in range(32)]
old+=['LDR'+str(i) for i in range(16)]
old+=['EDR'+str(i) for i in range(16)]
old+=['FPE'+str(i) for i in range(16)]
old+=['MTR'+str(i) for i in range(16)]
old+=['RLT'+str(i) for i in range(16)]
old+=['RWR'+str(i) for i in range(16)]
old+=['JOC'+str(i) for i in range(16)]
old+=['DYN'+str(i) for i in range(24)]
old+=['DTS'+str(i) for i in range(24)]
old+=['SCW'+str(i) for i in range(24)]
arms=['IDR'+str(i) for i in range(30)]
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
        for a,b in pairs:
            net=stats[a]-stats[b]
            res.setdefault((a,b,v),{})[s]=(net.sum()*100/counts.sum(),(net[d].sum(1)*100/den).astype(np.float32))
rows=[]
for (a,b,v),result in res.items():
    x,y=result["wisig"],result["lora"]
    result["equal"]=((x[0]+y[0])/2,(x[1]+y[1])/2)
    for s,(value,sims) in result.items():
        lo,hi=np.quantile(sims,[.025,.975])
        rows.append(dict(a=a,b=b,scene=v,side=s,delta=value,lower=lo,upper=hi))
print(json.dumps(rows,allow_nan=False))
