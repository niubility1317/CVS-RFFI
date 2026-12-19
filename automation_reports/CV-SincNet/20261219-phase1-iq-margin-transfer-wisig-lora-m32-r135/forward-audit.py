"""After-scoring joint correctness table. Reuse only the completed rows, with no new inference."""
import sys,os,json
from pathlib import Path
import numpy as np

release,r98,r100,r107,r110,r111,r113,r114,r115,r117,r118,r120,r122,r123,r126,r127,r128,r130,r134,r135=map(Path,sys.argv[1:21])
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(release))
from score import load,validate,VIEWS,SPLITS
from score_coordinate_seeds import HISTORY
from bindings import SIM
from predict import modes
sys.path.insert(0,str(SIM))
from experiments.pamf_lora_main.data import TARGET

cases=[(r117,'SIR1'),(r128,'PDV4'),(r128,'PDV12')]+[(r134,'FPE'+str(i)) for i in (12,13,14,15)]+[(r135,'MTR'+str(i)) for i in range(16)]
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
    t,p,u=[decisions(r134,'FPE'+str(j)) for j in (12,13,15)]
    parent=decisions(r134,"FPE14")
    for j in range(16):
        key='MTR'+str(j)
        chosen=decisions(r135,key)
        possible=t|p|u
        all_lost=anchor&~possible
        masks=dict(prior=anchor,chosen=chosen,fpe=parent,possible=~anchor&possible,
            recovered_with_forward_solution=~anchor&possible&chosen,
            missed_with_forward_solution=~anchor&possible&~chosen,
            beyond_forward_fix=~anchor&~possible&chosen,
            beyond_forward_harm=anchor&t&p&u&~chosen,
            all_forward_lost=all_lost,protected_all_forward=all_lost&chosen,
            partial_forward_harm=anchor&~(t&p&u)&possible&~chosen,
            partial_forward_protected=anchor&~(t&p&u)&possible&chosen,
            regain_vs_parent=~parent&chosen,loss_vs_parent=parent&~chosen,
            clean_regain=~anchor&chosen&clean[None],clean_harm=anchor&~chosen&clean[None])
        for i,v in enumerate([*VIEWS,'six']):
            sl=slice(i,i+1) if i<7 else slice(1,None)
            item={k:int(mask[sl].sum()) for k,mask in masks.items()}
            item['fix']=item['beyond_forward_fix']+item['recovered_with_forward_solution']
            item['harm']=item['beyond_forward_harm']+item['partial_forward_harm']+item['all_forward_lost']-item['protected_all_forward']
            item['net']=item['fix']-item['harm']
            assert item['net']==item['chosen']-item['prior']
            rows.append(dict(side=side,key=key,scene=v,n=int(anchor[sl].size),**item))
print(json.dumps(rows))
