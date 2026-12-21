"""Paired receiver contrasts computed after all PXC rows have finished scoring."""
from pathlib import Path
import json,sys
import numpy as np

pdv,rfd,lcf,axc,vfn,ecd,erp,pxc=map(Path,sys.argv[1:])
scenes=['six','clean','practical_high','practical_mid','practical_low_suburban',
        'practical_high_urban','practical_mid_urban','practical_low_urban']
sides=['wisig','lora']
codes="ABCDEFGHIJKLMNOPQRST"
def make_label(i):
    return "PXC"+str(i)
def read(side,path,k):
    root=path.with_name(path.name+"-scores") if side=="lora" else path
    m=json.loads((root/side/k/"metrics.json").read_text())
    assert m["arm"]==k and m["side"]==side
    return m['details']

systems=[(pdv,'PDV4'),(rfd,'RFD25'),(lcf,'LCF1')]+[(axc,'AXC'+str(i)) for i in range(160)]+[(vfn,'VFN'+str(i)) for i in range(160)]+[(ecd,'ECD'+str(i)) for i in range(160)]+[(erp,'ERP'+str(i)) for i in range(160)]+[(pxc,make_label(i)) for i in range(160)]
scores={side:{key:read(side,path,key) for path,key in systems} for side in sides}
groups={c:[make_label(20*g+j) for g in range(8)] for j,c in enumerate(codes)}
groups.update({'b'+c:['AXC'+str(20*g+j) for g in range(8)] for j,c in enumerate(codes)})
groups.update({'v'+c:['VFN'+str(20*g+j) for g in range(8)] for j,c in enumerate(codes)})
groups.update({'e'+c:['ECD'+str(20*g+j) for g in range(8)] for j,c in enumerate(codes)})
groups.update({'r'+c:['ERP'+str(20*g+j) for g in range(8)] for j,c in enumerate(codes)})
groups['base']=['PDV4']*8
designs=[["A","base"],["B","base"],["C","base"],["D","base"],["E","base"],["F","base"],["G","base"],["H","base"],["I","base"],["J","base"],["K","base"],["L","base"],["M","base"],["N","base"],["O","base"],["P","base"],["Q","base"],["R","base"],["S","base"],["T","base"],["A","bH"],["B","bH"],["C","bH"],["D","bH"],["E","bH"],["F","bH"],["G","bH"],["H","bH"],["I","bH"],["J","bH"],["K","bH"],["L","bH"],["M","bH"],["N","bH"],["O","bH"],["P","bH"],["Q","bH"],["R","bH"],["S","bH"],["T","bH"],["B","A"],["C","A"],["C","B"],["D","C"],["E","D"],["F","E"],["G","F"],["H","G"],["I","G"],["J","H"],["J","I"],["J+G","H+I"],["K","J"],["L","C"],["M","E"],["N","F"],["O","G"],["P","H"],["Q","I"],["R","J"],["S","K"],["T","K"],["T","S"],["S","R"],["M","L"],["N","M"],["O","N"],["P","O"],["Q","O"],["R","P"],["R","Q"],["R+O","P+Q"],["C","rG"],["G","rI"],["H","rQ"],["T","rT"],["T","eT"],["T","vT"],["R","rG"],["S","rG"],["T","rG"]]
pairs=[(make_label(j),b) for j in range(160) for b in ('PDV4','RFD25','LCF1','AXC159','VFN159','ECD159','ERP159')]
for a,b in designs:
    if '+' not in a and b!='base':
        pairs.extend(zip(groups[a],groups[b],strict=True))
pairs=list(dict.fromkeys(pairs))
results=[]
for scene in scenes:
    vals={}
    for i,side in enumerate(sides):
        data=scores[side]
        rx=sorted(data['PDV4'][scene]['rx'])
        n=len(rx)
        draws=np.random.default_rng(2026122502+i).integers(n,size=(20000,n))
        weights=np.stack([(draws==idx).sum(1) for idx in range(n)]).astype(np.float64)
        sizes=np.array([data['PDV4'][scene]['rx'][r]['restored']['n'] for r in rx])
        assert sizes.sum()==(33600 if side=='wisig' else 6000)*(6 if scene=='six' else 1)
        counts={}
        for k,record in data.items():
            table=record[scene]['rx']
            assert sorted(table)==rx and np.array_equal([table[r]['restored']['n'] for r in rx],sizes)
            counts[k]=np.array([table[r]['restored']['correct'] for r in rx])
        def term(tag):
            return sum(np.stack([counts[k] for k in groups[t]]) for t in tag.split('+'))
        matched=np.stack([term(a)-term(b) for a,b in designs])
        group_net=matched.sum(2)*100/sizes.sum()
        diff=np.concatenate([matched.mean(1),np.stack([counts[a]-counts[b] for a,b in pairs])])
        vals[side]=diff,weights,sizes,group_net
    labels=designs+pairs
    for start in range(0,len(labels),96):
        sub=labels[start:start+96]
        entries={}
        for side,(delta,weights,sizes,gnet) in vals.items():
            d=delta[start:start+len(sub)]
            entries[side]=(100*d.sum(1)/sizes.sum(),100*(d@weights)/(sizes@weights),gnet)
        entries['equal']=tuple((x+y)/2 for x,y in zip(*entries.values(),strict=True))
        for side,(point,distribution,gnet) in entries.items():
            lo,hi=np.quantile(distribution,[.025,.975],axis=1)
            for idx,(a,b) in enumerate(sub):
                j=start+idx
                avg=j<len(designs)
                item=dict(side=side,scene=scene,a=a,b=b,delta=point[idx],lower=lo[idx],upper=hi[idx])
                if avg:
                    assert abs(item['delta']-gnet[j].mean())<1.e-8
                    item.update(positive=int((gnet[j]>0).sum()),negative=int((gnet[j]<0).sum()),
                                **{'g'+str(k*8):float(d) for k,d in enumerate(gnet[j])})
                results.append(item)
print(json.dumps(results,allow_nan=False))
