"""Aggregate the matched physical receiver counts before the bootstrap."""
import sys,json
import numpy as np
from pathlib import Path
r98,r100,r117,r122,r123,r125,r126,r127,r128,r129=map(Path,sys.argv[1:])
fixed={'AVP14':r98,'SRK1':r100,'SIR1':r117,'GPR22':r122,'SWC16':r126}
keys=['TWP16','TWP24','TWP31']+['AST'+str(i) for i in range(16,24)]+['PDV'+str(i) for i in range(32)]
def group(k):
    if k in fixed:return [(fixed[k],k)]
    i=int(k[3:])
    if k.startswith('TWP'):
        return [(r123,k),(r125,'TRP'+str(i)),(r125,'TRP'+str(i+32))]
    j=i+16 if k.startswith('AST') else i
    return [(r127 if k.startswith('AST') else r128,k),(r129,'PDR'+str(j)),(r129,'PDR'+str(j+40))]
def acquire(path,key,side):
    if side=='lora':path=path.with_name(path.name+'-scores')
    obj=json.loads((path/side/key/'metrics.json').read_text())
    assert obj['side']==side and obj['arm']==key
    return obj['details']
pairs=[(a,b) for j,a in enumerate(keys) for b in [*fixed,*keys[:j]]]
stats={}
for i,side in enumerate(['wisig','lora']):
    scores={k:[acquire(*loc,side) for loc in group(k)] for k in [*keys,*fixed]}
    for view in ['six','practical_low_suburban','practical_low_urban','clean']:
        rx=sorted(scores['SIR1'][0][view]['rx'])
        samples=np.random.default_rng(2026122502+i).integers(len(rx),size=(20000,len(rx)))
        counts=np.array([scores['SIR1'][0][view]['rx'][r]['restored']['n'] for r in rx])
        boot=counts[samples].sum(1)
        values={}
        for k,items in scores.items():
            correct=[]
            for obj in items:
                data=obj[view]['rx']
                assert sorted(data)==rx and np.array_equal(counts,[data[r]['restored']['n'] for r in rx])
                correct.append([data[r]['restored']['correct'] for r in rx])
            values[k]=np.array(correct)
        for a,b in pairs:
            diff=values[a]-values[b]
            assert diff.shape==(3,len(rx))
            net=diff.mean(0)
            stats.setdefault((a,b,view),{})[side]=(diff.sum(1)*100/counts.sum(),
                     (net[samples].sum(1)*100/boot).astype(np.float32))
out=[]
for (a,b,v),val in stats.items():
    val['equal']=tuple((x+y)/2 for x,y in zip(val['wisig'],val['lora']))
    for side,(ds,sim) in val.items():
        lo,hi=np.quantile(sim,[.025,.975])
        out.append(dict(a=a,b=b,scene=v,side=side,delta=ds.mean(),lower=lo,upper=hi,
                        delta_a=ds[0],delta_b=ds[1],delta_c=ds[2],new_delta=ds[1:].mean()))
print(json.dumps(out,allow_nan=False))
