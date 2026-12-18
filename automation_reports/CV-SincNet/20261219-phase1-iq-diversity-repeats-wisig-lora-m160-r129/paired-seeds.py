"""After-scoring joint correctness table. Reuse only the completed rows, with no new inference."""
import sys,os,json
from pathlib import Path
import numpy as np

release,r98,r100,r107,r110,r111,r113,r114,r115,r117,r118,r120,r122,r123,r125,r126,r127,r128,r129=map(Path,sys.argv[1:20])
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(release))
from score import load,validate,VIEWS,SPLITS
from score_coordinate_seeds import HISTORY
from bindings import SIM
from predict import modes
sys.path.insert(0,str(SIM))
from experiments.pamf_lora_main.data import TARGET

cases=[(r117,'SIR1'),(r127,'AST18')]+[(r129,'PDR'+str(i)) for i in range(80)]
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
    def observed(group):
        return np.stack([decisions(path,name)==truth[None] for path,name in group])
    references={
        'SIR1':np.broadcast_to(before,(3,*before.shape)),
        'TWP24':observed([(r123,'TWP24'),(r125,'TRP24'),(r125,'TRP56')]),
        'AST18':observed([(r127,'AST18'),(r129,'PDR34'),(r129,'PDR74')])
    }
    for j in range(32):
        key='PDV'+str(j)
        actual=observed([(r128,key),(r129,'PDR'+str(j)),(r129,'PDR'+str(j+40))])
        for name,baseline in references.items():
            for idx,scene in [(0,'clean'),(3,VIEWS[3]),(6,VIEWS[6]),(7,'six')]:
                sl=slice(idx,idx+1) if idx<7 else slice(1,None)
                hit=actual[:,sl]
                old=baseline[:,sl]
                fixes=hit&~old
                losses=old&~hit
                record=dict(side=side,key=key,reference=name,scene=scene)
                for measure,flags in [('fix',fixes),('harm',losses)]:
                    counts=flags.sum(0)
                    for t,letter in enumerate('abc'):
                        record[measure+'_'+letter]=int(flags[t].sum())
                    record[measure+'_stable']=int((counts==3).sum())
                    record[measure+'_twice']=int((counts>=2).sum())
                    record[measure+'_any']=int((counts>0).sum())
                    record[measure+'_clean']=int(((counts==3)&clean[None]).sum())
                    record[measure+'_each_clean']=float((flags&clean[None,None]).sum()/3)
                record['average_net']=float((fixes.sum()-losses.sum())/3)
                record['clean_net']=record['fix_each_clean']-record['harm_each_clean']
                record['stable_net']=record['fix_stable']-record['harm_stable']
                rows.append(record)
print(json.dumps(rows))
