"""After-scoring joint correctness table. Reuse only the completed rows, with no new inference."""
import sys,os,json
from pathlib import Path
import numpy as np

release,r98,r100,r107,r110,r111,r113,r114,r115,r117,r118,r120,r122,r123,r126,r127,r128,r130,r134=map(Path,sys.argv[1:20])
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(release))
from score import load,validate,VIEWS,SPLITS
from score_coordinate_seeds import HISTORY
from bindings import SIM
from predict import modes
sys.path.insert(0,str(SIM))
from experiments.pamf_lora_main.data import TARGET

cases=[(r117,'SIR1'),(r128,'PDV4'),(r128,'PDV12')]+[(r134,'FPE'+str(i)) for i in range(16)]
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
    anchor=decisions(r128,'PDV4')
    other=decisions(r130,'NRW25')
    for j in (0,4,8,12):
        t,p,selected,both=[decisions(r134,"FPE"+str(j+i)) for i in range(4)]
        candidates=t|p|both
        masks=dict(base=anchor,temporal=t,nonlinear=p,joint=both,selected=selected,
           possible=~anchor&candidates,at_risk=anchor&~(t&p&both),
           only_temporal=~anchor&t&~p&~both,only_nonlinear=~anchor&~t&p&~both,
           only_joint=~anchor&~t&~p&both,
           either_single=~anchor&(t|p),both_singles=~anchor&t&p,
           joint_drops_single=~anchor&(t|p)&~both,
           harms_only_joint=anchor&t&p&~both,avoided_harms=anchor&~(t&p&both)&selected,
           harmful_all=anchor&~candidates,unchanged_lost=anchor&~candidates&~selected,
           escaped_all=~anchor&~candidates&selected,correct_lost_all_right=anchor&t&p&both&~selected,
           selected_fix=~anchor&selected,selected_harm=anchor&~selected,
           correctable_left=~anchor&candidates&~selected,
           new_vs_all=~anchor&~other&~y&selected,
           helped_clean=~anchor&selected&clean[None],hurt_clean=anchor&~selected&clean[None],
           forced_joint_fix=~anchor&both,forced_joint_harm=anchor&~both)
        for i,scene in enumerate([*VIEWS,'six']):
            sl=slice(i,i+1) if i<7 else slice(1,None)
            row={name:int(mask[sl].sum()) for name,mask in masks.items()}
            row['net']=row['selected_fix']-row['selected_harm']
            assert row['net']==row['selected']-row['base']
            assert row['possible']==row['either_single']+row['only_joint']
            rows.append(dict(side=side,key='FPE'+str(j+2),scene=scene,n=int(anchor[sl].size),**row))
print(json.dumps(rows))
