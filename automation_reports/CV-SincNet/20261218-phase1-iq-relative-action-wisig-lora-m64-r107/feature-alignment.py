"""Read precomputed training-source interventions. No model, sample generation, or test data."""
import json,sys
from pathlib import Path
import torch
torch.set_num_threads(2)
root=Path(sys.argv[1])
out=[]
for side in ('wisig','lora'):
    bank=[]
    for j in range(4):
        q=torch.load(str(root/side/f'shard{j}.pt'),mmap=True,weights_only=True,map_location='cpu')
        assert q['index']==j and q['meta']['side']==side and q['meta']['stage']=='RAC0'
        _,targets,info,refs=q['data']
        bank.append((targets,info,refs))
    z,info,refs=[torch.cat(x) for x in zip(*bank)]
    assert z.shape==(40000,61,11) and refs.shape==(40000,2) and len(info[:,0].unique())==1600
    valid=info[:,3]>=0
    z,info,refs=z[valid],info[valid],refs[valid]
    hits=z[...,0].bool()
    prior=hits.gather(1,refs)
    old=hits[:,:21].any(1)
    novel=~old&hits[:,21:].any(1)
    columns=['margin','joint','sequence','time','pa','frequency','response','tf','temporal','stable_joint']
    # Equal branch proxy and always-retain tie breaking.
    features=torch.cat((z[:,:,1:],z[:,:,2:9].mean(2,True)),2)
    columns.append("mean_seven")
    for i,anchor in enumerate(('AVP14','SRK1')):
        keep=prior[:,i].bool()
        baseline=features.gather(1,refs[:,i,None,None].expand(-1,1,len(columns)))
        for subset,start in (('all',0),('new',21)):
            benefit=hits[:,start:]&~keep[:,None]
            harm=~hits[:,start:]&keep[:,None]
            for col,name in enumerate(columns):
                value=features[:,start:,col]
                before=baseline[:,0,col]
                change=value-before[:,None]
                best,arg=value.max(1)
                active=best>before
                chosen=hits.gather(1,(arg+start)[:,None]).flatten()
                restored=torch.where(active,chosen,keep)
                good=restored&~keep
                bad=~restored&keep
                counts={
                    'can_recover':benefit.any(1),'risk_present':harm.any(1),'gain_options':benefit.sum(1),
                    'harm_options':harm.sum(1),'gain_aligned':((change>0)&benefit).sum(1),
                    'gain_tied':((change==0)&benefit).sum(1),'harm_aligned':((change<0)&harm).sum(1),
                    'harm_tied':((change==0)&harm).sum(1),'initial_miss':~keep,'changed':active,
                    'fix':good,'damage':bad,'new_possible':novel,'new_fix':novel&restored,
                    'other_fixes':~keep&prior[:,1-i],'other_harms':keep&~prior[:,1-i]}
                for v in (-1,0,1,2,3,4,5):
                    mask=info[:,3]>=0 if v<0 else info[:,3]==v
                    row={k:int(x[mask].sum()) for k,x in counts.items()}
                    if name=='margin' and not (row['damage']==0 and row['fix']==row['can_recover']):
                        raise ValueError("Teacher decision and margin contradict each other")
                    out.append(dict(side=side,reference=anchor,subset=subset,feature=name,
                                    scene=v,n=int(mask.sum()),**row))
print(json.dumps(out,allow_nan=False))
