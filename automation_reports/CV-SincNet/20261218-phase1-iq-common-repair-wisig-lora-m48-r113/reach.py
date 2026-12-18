"""Matched direction reach and paired clean-teacher effects. Reuse only the completed rows, with no new inference."""
import sys,os,json
from pathlib import Path
import numpy as np

release,r98,r100,r107,r110,r111,r113=map(Path,sys.argv[1:8])
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(release))
from score import load,validate,VIEWS,SPLITS
from score_coordinate_seeds import HISTORY
from bindings import SIM
from predict import modes
sys.path.insert(0,str(SIM))
from experiments.pamf_lora_main.data import TARGET

cases=[(r107,'RAC30'),(r107,'RAC10')]
cases.extend([(r110,'DHP20'),(r110,'DHP22'),(r110,'DHP40'),(r111,'RBG20'),(r111,'RBG28'),(r111,'RBG47')])
cases.extend((r113,'CPR'+str(i)) for i in range(24))
rows=[]
for side,n in [('wisig',33600),('lora',6000)]:
    def folder(root,key):
        if side=='lora':
            root=root.with_name(root.name+'-scores')
        return root/side/key
    groups=SPLITS if side=='wisig' else dict.fromkeys(TARGET,2000)
    ref=folder(r98,'AVP14')
    raw,ids=validate(ref,side,'AVP14',groups)
    for run,key in [(r100,'SRK1'),*cases]:
        assert (folder(run,key)/'metrics.json').is_file()
    _,truth,_=load(ref,side,'AVP14',HISTORY/'official-target.zip' if side=='lora' else None)
    assert len(truth)==n
    def decisions(run,key):
        p,idx=validate(folder(run,key),side,key,groups)
        assert all(np.array_equal(ids[g],idx[g]) for g in ids)
        assert np.array_equal(raw[:,:,0],p[:,:,0])
        hit=p[:,:,modes(key).index('restored')]==truth[None]
        stats=json.loads((folder(run,key)/'metrics.json').read_text())['summary']
        for v,h in zip([*VIEWS,'six'],[*hit,hit[1:]],strict=True):
            assert int(h.sum())==stats[v]['restored']['correct']
        return hit
    a,b=decisions(r98,'AVP14'),decisions(r100,'SRK1')

    clean=raw[0,:,0]==truth
    for lead in range(0,24,3):
        f,g,h=[decisions(r113,'CPR'+str(lead+i)) for i in range(3)]
        # The selective policy uses either the unmodified SRK1 or the full step.
        assert not ((h!=f)&(h!=b)).any()
        miss=~a&~b
        keep=a&b
        paired=clean[None]
        flags=dict(common=miss,right=keep,reachable=miss&(f|g|h),
                   full_only=miss&f&~g,soft_only=miss&g&~f,both=miss&g&f,
                   full_recovered=miss&f,full_harm=keep&~f,
                   soft_recovered=miss&g,soft_harm=keep&~g,
                   selective_recovered=miss&h,selective_harm=keep&~h,
                   full_soft_harm=keep&~f&~g,soft_only_harm=keep&~g&f,
                   full_only_harm=keep&g&~f,soft_vs_prior_fix=g&~b,soft_vs_prior_harm=~g&b,
                   raw_had_it=miss&(raw[:,:,0]==truth[None]),
                   raw_restored=miss&(raw[:,:,0]==truth[None])&g,
                   raw_lost=miss&(raw[:,:,0]!=truth[None]),raw_lost_restored=miss&(raw[:,:,0]!=truth[None])&g)
        for flag,mask in [('clean_hit',paired),('clean_miss',~paired),('all',np.ones_like(paired))]:
            counts={name:(t&mask).sum(axis=1) for name,t in flags.items()}
            for j,scene in enumerate([*VIEWS,'six']):
                vals={k:int(q[j] if j<len(q) else q[1:].sum()) for k,q in counts.items()}
                rows.append(dict(side=side,lead='CPR'+str(lead),soft='CPR'+str(lead+1),scene=scene,clean=flag,**vals))
print(json.dumps(rows))
