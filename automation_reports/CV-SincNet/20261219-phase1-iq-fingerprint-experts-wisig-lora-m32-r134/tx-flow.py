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
        return p[:,:,modes(key).index("restored")].astype(np.int64)
    origin=decisions(r128,"PDV4")
    y=raw[:,:,0]==truth[None]
    clean=raw[0,:,0]==truth

    C=len(np.unique(truth))
    for j in [2,6,10,12,13,14,15]:
        key="FPE"+str(j)
        final=decisions(r134,key)
        for i,view in enumerate([*VIEWS,"six"]):
            ix=slice(i,i+1) if i<7 else slice(1,None)
            src,dst=origin[ix],final[ix]
            target=np.broadcast_to(truth,src.shape)
            wrong=src!=dst
            for a0 in range(C):
                for a1 in range(C):
                    if a0==a1:continue
                    take=wrong&(src==a0)&(dst==a1)
                    fix=take&(target==a1)
                    harm=take&(target==a0)
                    rows.append(dict(side=side,key=key,scene=view,old=a0,new=a1,
                                     count=int(take.sum()),fix=int(fix.sum()),harm=int(harm.sum()),
                                     clean_harm=int((harm&clean[None]).sum()),
                                     clean_fix=int((fix&clean[None]).sum())))
print(json.dumps(rows))
