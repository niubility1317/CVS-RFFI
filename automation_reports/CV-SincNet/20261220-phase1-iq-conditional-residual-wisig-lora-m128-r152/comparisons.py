"""Paired whole-receiver resampling using only completed aggregate scores."""
import json,sys
import numpy as np
from pathlib import Path

r89,r98,r100,r105,r107,r110,r111,r113,r114,r115,r117,r118,r120,r122,r123,r126,r127,r128,r130,r131,r132,r133,r134,r135,r136,r137,r138,r139,r140,r141,r142,r143,r144,r145,r146,r147,r148,r149,r150,r151,r152=map(Path,sys.argv[1:42])
def get(k,side):
    folder=r89 if k=="SFD11" else r98 if k=="AVP14" else r100 if k=="SRK1" else r105 if k.startswith("STC") else r107 if k.startswith("RAC") else r110 if k.startswith("DHP") else r111 if k.startswith("RBG") else r113 if k.startswith("CPR") else r114 if k.startswith("NDT") else r115 if k.startswith("EQA") else r117 if k.startswith("SIR") else r118 if k.startswith("PRR") else r120 if k.startswith("JFR") else r122 if k.startswith("GPR") else r123 if k.startswith("TWP") else r126 if k.startswith("SWC") else r127 if k.startswith("AST") else r128 if k.startswith("PDV") else r130 if k.startswith("NRW") else r131 if k.startswith("BCL") else r132 if k.startswith("LDR") else r133 if k.startswith("EDR") else r134 if k.startswith("FPE") else r135 if k.startswith("MTR") else r136 if k.startswith("RLT") else r137 if k.startswith("RWR") else r138 if k.startswith("JOC") else r139 if k.startswith("DYN") else r140 if k.startswith("DTS") else r141 if k.startswith("SCW") else r142 if k.startswith("IDR") else r143 if k.startswith("RFD") else r144 if k.startswith("NPR") else r145 if k.startswith("CKD") else r146 if k.startswith("CGE") else r147 if k.startswith("MCR") else r148 if k.startswith("DPC") else r149 if k.startswith("LCF") else r150 if k.startswith("CPK") else r151 if k.startswith("WAC") else r152
    if side=="lora":
        folder=folder.with_name(folder.name+"-scores")
    if k in ('TC1','PR5'):
        history=r98.parent/'20261217-phase1-iq-path-replay-wisig-lora-m40-r80-independent-scoring'/'official-labels'
        mapping=json.loads((history/'config.json').read_text())
        folder=(history/'scores'/mapping['mapping'][k] if side=='lora' else r98.parent/mapping['wisig_mapping'][k])
    m=json.loads((folder/side/k/"metrics.json").read_text())
    assert m["arm"]==k and m["side"]==side
    return m["details"]

old=['TC1','PR5','AVP14','SRK1','SIR1','GPR22','TWP16','TWP24','TWP31','SWC16']+['AST'+str(i) for i in range(16,24)]+['PDV'+str(i) for i in range(32)]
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
old+=['IDR'+str(i) for i in range(30)]
old+=['RFD'+str(i) for i in range(48)]
old+=['NPR'+str(i) for i in range(48)]
old+=['CKD'+str(i) for i in range(48)]
old+=['CGE'+str(i) for i in range(48)]
old+=['MCR'+str(i) for i in range(64)]
old+=['DPC'+str(i) for i in range(64)]
old+=['LCF'+str(i) for i in range(64)]
old+=['CPK'+str(i) for i in range(64)]
old+=['WAC'+str(i) for i in range(64)]
arms=['CNR'+str(i) for i in range(64)]
pairs=[(a,b) for j,a in enumerate(arms) for b in old+arms[:j]]
grouped_only=False
# Equal training-group weighting is applied before sampling receivers. A repeated
# use of the same physical receiver therefore contributes one sampling unit.
codes=list("ABCDEFGH")
grouped={letter:['CNR'+str(8*g+i) for g in range(8)] for i,letter in enumerate(codes)}
grouped["old"]=['LCF1']
grouped["base"]=["PDV4"]
contrasts=[(a,b) for a in codes for b in ['base','old']]+[(a,b) for i,a in enumerate(codes) for b in codes[:i]]
details={side:{a:get(a,side) for a in arms+old} for side in ('wisig','lora')}
rows=[]
for v in ["six","practical_low_suburban","practical_low_urban","clean"]:
    data={}
    for i,side in enumerate(("wisig","lora")):
        scores=details[side]
        rx=sorted(scores["AVP14"][v]["rx"])
        n=len(rx)
        d=np.random.default_rng(2026122502+i).integers(n,size=(20000,n))
        w=np.stack([(d==k).sum(1) for k in range(n)]).astype(np.float64)
        stats={}
        for name,meta in scores.items():
            p=meta[v]["rx"]
            assert sorted(p)==rx
            sizes=np.array([p[r]["restored"]["n"] for r in rx])
            if not stats:counts=sizes
            assert np.array_equal(counts,sizes)
            stats[name]=np.array([p[r]["restored"]["correct"] for r in rx])
        den=counts@w
        if grouped_only:
            stats={key:np.mean([stats[t] for t in lines],axis=0) for key,lines in grouped.items()}
        data[side]=stats,w,den,counts
    comparisons=contrasts if grouped_only else pairs
    for start in range(0,len(comparisons),128):
        chunk=comparisons[start:start+128]
        result={}
        for side,(stats,w,den,counts) in data.items():
            net=np.stack([stats[a]-stats[b] for a,b in chunk])
            result[side]=(net.sum(1)*100/counts.sum(),net@w*100/den)
        result["equal"]=tuple(.5*(x+y) for x,y in zip(result["wisig"],result["lora"]))
        for side,(point,distribution) in result.items():
            lo,hi=np.quantile(distribution,[.025,.975],axis=1)
            for (a,b),value,l,h in zip(chunk,point,lo,hi,strict=True):
                rows.append(dict(a=a,b=b,scene=v,side=side,delta=value,lower=l,upper=h))
print(json.dumps(rows,allow_nan=False))
