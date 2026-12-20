"""Within-receiver contrasts after all CNR and WAC predictions have been scored."""
import json,sys
from pathlib import Path
import numpy as np

prior,now=map(Path,sys.argv[1:3])
def load(folder,side,key):
    if side=='lora':
        folder=folder.with_name(folder.name+'-scores')
    record=json.loads((folder/side/key/'metrics.json').read_text())
    assert record['side']==side and record['arm']==key
    return record['details']

# P, Q and R are A, E and F of R151. The other letters refer to R152.
designs=[('novel_plain','A','P'),('novel_teacher','R','Q'),
         ('teacher_plain','Q','P'),('teacher_novel','R','A'),
         ('interaction_novel','RP','QA'),('global','B','A'),('free','C','A'),
         ('fixed','D','A'),('grouped','E','A'),('twins_alone','F','E'),
         ('branches_alone','G','E'),('both','H','E'),('add_twins','H','G'),
         ('add_branches','H','F'),('interaction_joint','HE','FG'),('total','H','A')]
scenes=['six','clean','practical_high','practical_mid','practical_low_suburban',
        'practical_high_urban','practical_mid_urban','practical_low_urban']
sides=['wisig','lora']
records={}
for side in sides:
    def cells(k,idx):
        return [load(prior if k=='WAC' else now,side,k+str(8*g+idx)) for g in range(8)]
    records[side]={c:cells('CNR',i) for i,c in enumerate('ABCDEFGH')}
    records[side].update({c:cells('WAC',i) for i,c in zip((0,4,5),'PQR',strict=True)})

results=[]
for view in scenes:
    stats={}
    for i,side in enumerate(sides):
        raw=records[side]
        example=raw['P'][0][view]['rx']
        keys=sorted(example)
        n=len(keys)
        assert n==(7 if side=='wisig' else 15)
        sizes=np.array([example[r]['restored']['n'] for r in keys])
        draws=np.random.default_rng(2026122502+i).integers(n,size=(20000,n))
        weights=np.stack([(draws==idx).sum(1) for idx in range(n)]).astype(np.float64)
        assert sizes.sum()==(33600 if side=='wisig' else 6000)*(6 if view=='six' else 1)
        values={}
        for c,groups in raw.items():
            table=[t[view]['rx'] for t in groups]
            assert all(sorted(row)==keys and np.array_equal([row[r]['restored']['n'] for r in keys],sizes) for row in table)
            values[c]=np.array([[row[r]['restored']['correct'] for r in keys] for row in table])
        net=np.stack([sum(values[c] for c in add)-sum(values[c] for c in sub) for _,add,sub in designs])
        net=np.concatenate((net,net.mean(1,keepdims=True)),1)
        stats[side]=(net.sum(2)*100/sizes.sum(),net@weights*100/(sizes@weights))
    stats['equal']=tuple(.5*(a+b) for a,b in zip(*[stats[side] for side in sides],strict=True))
    for side,(means,draws) in stats.items():
        lo,hi=np.quantile(draws,[.025,.975],axis=-1)
        for i,(name,add,sub) in enumerate(designs):
            pos=int((means[i,:8]>0).sum())
            neg=int((means[i,:8]<0).sum())
            for j in range(9):
                results.append(dict(side=side,scene=view,contrast=name,plus=add,minus=sub,
                    generator='all' if j==8 else 'CPK'+str(j*8),delta=means[i,j],lower=lo[i,j],upper=hi[i,j],
                    pos=pos,neg=neg))
print(json.dumps(results,allow_nan=False))
