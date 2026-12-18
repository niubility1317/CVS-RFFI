"""After-scoring joint correctness table. Reuse only the completed rows, with no new inference."""
import sys,os,json
from pathlib import Path
import numpy as np

release,r98,r100,r107,r110,r111,r113,r114,r115,r117,r118,r120,r122,r123,r125,r126,r127,r128=map(Path,sys.argv[1:19])
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(release))
from score import load,validate,VIEWS,SPLITS
from score_coordinate_seeds import HISTORY
from bindings import SIM
from predict import modes
sys.path.insert(0,str(SIM))
from experiments.pamf_lora_main.data import TARGET

cases=[(r117,'SIR1'),(r127,'AST18')]+[(r128,'PDV'+str(i)) for i in range(32)]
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
        return p[:,:,modes(key).index("restored")].astype(np.int64)
    origin=decisions(r117,"SIR1")
    y=raw[:,:,0]==truth[None]
    clean=raw[0,:,0]==truth

    before=origin==truth[None]
    outputs=[('AST18',decisions(r127,'AST18')==truth[None])]
    outputs.extend(('PDV'+str(i),decisions(r128,'PDV'+str(i))==truth[None]) for i in range(32))
    for index in (16,24,31):
        name='TWP'+str(index)
        history=np.stack([decisions(r123,name),decisions(r125,'TRP'+str(index)),decisions(r125,'TRP'+str(index+32))])
        times=(history==truth[None,None]).sum(0)
        allfix=~before&(times==3)
        allharm=before&(times==0)
        unanimous_hit=(times==3)&before
        unanimous_miss=(times==0)&~before
        mixed=(times>0)&(times<3)
        for key,actual in outputs:
            flags=dict(old_harm=allharm,old_fix=allfix,recovered=allharm&actual,
                       recovered_clean=allharm&actual&clean[None],lost=allfix&~actual,
                       lost_clean=allfix&~actual&clean[None],new_harm=unanimous_hit&~actual,
                       new_harm_clean=unanimous_hit&~actual&clean[None],new_fix=unanimous_miss&actual,
                       new_fix_clean=unanimous_miss&actual&clean[None],
                       mixed_win=mixed&actual&~before,mixed_loss=mixed&~actual&before)
            for i,v in enumerate([*VIEWS,'six']):
                sl=slice(i,i+1) if i<7 else slice(1,None)
                nums={field:int(t[sl].sum()) for field,t in flags.items()}
                net=int(actual[sl].sum())-int(before[sl].sum())
                assert net==nums['old_fix']-nums['old_harm']+nums['recovered']-nums['lost']+nums['new_fix']-nums['new_harm']+nums['mixed_win']-nums['mixed_loss']
                rows.append(dict(side=side,key=key,history=name,scene=v,**nums,net=net))
print(json.dumps(rows))
