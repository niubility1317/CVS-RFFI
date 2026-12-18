"""After-scoring joint correctness table. Reuse only the completed rows, with no new inference."""
import sys,os,json
from pathlib import Path
import numpy as np

release,r98,r100,r107,r110,r111,r113,r114,r115,r117,r118,r120,r122,r123,r126,r127,r128=map(Path,sys.argv[1:18])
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
cases.extend((r114,'NDT'+str(i)) for i in [2,3,8,9,14,15,20,21])
cases.extend((r115,'EQA'+str(i)) for i in [1,7,10,12,13,16,19])
cases.extend((r117,'SIR'+str(i)) for i in [0,1,2,3,4,5,7,13,15,17,19])
cases.extend((r118,'PRR'+str(i)) for i in range(32))
cases.extend((r120,'JFR'+str(i)) for i in range(32))
cases.extend((r122,'GPR'+str(i)) for i in range(32))
cases.extend((r123,'TWP'+str(i)) for i in range(32))
cases.extend((r126,'SWC'+str(i)) for i in range(32))
cases.extend((r127,'AST'+str(i)) for i in range(32))
cases.extend((r128,'PDV'+str(i)) for i in range(32))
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
    state=4*a.astype(np.int8)+2*b.astype(np.int8)
    for run,key in cases:
        c=decisions(run,key)
        same=~a&~b
        rg=same&y
        lost=same&~y
        paid=a&b&~c
        raw_only=y&~b
        prior_only=~y&b
        flags=dict(raw_had_it=rg,raw_restored=rg&c,neither=lost,novel=lost&c,paid_raw=paid&y,
                   eligible=raw_only,retained=raw_only&c,at_risk=prior_only,damaged=prior_only&~c,
                   created=~y&~b&c,destroyed=y&b&~c,raw_had_clean=rg&clean[None],
                   preserved_clean=rg&clean[None]&c,novel_clean=lost&clean[None]&c,
                   paid_clean=paid&clean[None],both_gain_before=a&b&y,paid_miss=paid&~y)
        extra={k:np.concatenate((t.sum(1),[t[1:].sum()])) for k,t in flags.items()}
        counts=np.stack([np.bincount(x,minlength=8) for x in state+c])
        for j,(scene,v) in enumerate(zip([*VIEWS,'six'],[*counts,counts[1:].sum(axis=0)],strict=True)):
            if key.startswith(('DHP','RBG')) and int(key[3:])%6==5:
                assert v[1]==v[6]==0
            rows.append(dict(side=side,key=key,scene=scene,n=int(v.sum()),**{k:int(t[j]) for k,t in extra.items()},both_missed=int(v[:2].sum()),
                      new_correct=int(v[1]),both_right=int(v[6:].sum()),new_wrong=int(v[6]),
                      only_srk=int(v[2:4].sum()),kept_srk=int(v[3]),only_avp=int(v[4:6].sum()),
                      kept_avp=int(v[5]),outside_net=int(v[1]-v[6]),
                      vs_avp=int(v[1]-v[6]+v[3]-v[4]),vs_srk=int(v[1]-v[6]+v[5]-v[2])))
print(json.dumps(rows))
