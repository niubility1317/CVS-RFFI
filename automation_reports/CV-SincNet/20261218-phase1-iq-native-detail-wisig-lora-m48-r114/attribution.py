"""Decompose changes of the three fusion policies against SRK1. Reuse only the completed rows, with no new inference."""
import sys,os,json
from pathlib import Path
import numpy as np

release,r98,r100,r107,r110,r111,r113,r114=map(Path,sys.argv[1:9])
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
cases.extend((r113,'CPR'+str(i)) for i in [7,10,13,19,22])
cases.extend((r114,'NDT'+str(i)) for i in range(24))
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
    y=raw[:,:,0]==truth[None]
    clean=raw[0,:,0]==truth

    cpr=decisions(r113,"CPR7")
    for start in range(0,24,6):
        endpoint,whole,local,fused,pick,hybrid=[decisions(r114,'NDT'+str(start+j)) for j in range(6)]
        assert not ((endpoint!=y)&(endpoint!=b)).any()
        for ai,bi,A,B in [(3,2,fused,local),(3,0,fused,endpoint),(5,4,hybrid,pick),(3,1,fused,whole)]:
            win=A&~B
            loss=B&~A
            good=~a&~b&~y
            bad=a&b&y
            flags=dict(extra=win&~b,safer=win&b,lost=loss&~b,worse=loss&b,
                       joint_win=good&win,joint_loss=good&loss,
                       new_unique=good&A&~whole&~local&~pick,
                       new_paid=bad&~A&whole&local&pick,
                       beyond_cpr=good&A&~cpr,miss_cpr=good&~A&cpr,
                       paid_over_cpr=bad&~A&cpr,saved_over_cpr=bad&A&~cpr)
            counts={k:np.concatenate((v.sum(1),[v[1:].sum()])) for k,v in flags.items()}
            for j,scene in enumerate([*VIEWS,'six']):
                item={k:int(v[j]) for k,v in counts.items()}
                item["net"]=item["extra"]+item["safer"]-item["lost"]-item["worse"]
                rows.append(dict(side=side,scene=scene,arm="NDT"+str(start+ai),
                                 ref="NDT"+str(start+bi),**item))
print(json.dumps(rows))