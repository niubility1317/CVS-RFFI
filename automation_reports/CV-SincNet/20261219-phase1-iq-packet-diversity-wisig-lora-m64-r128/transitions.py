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
        return p[:,:,modes(key).index("restored")].astype(np.int64)
    origin=decisions(r117,"SIR1")
    y=raw[:,:,0]==truth[None]
    clean=raw[0,:,0]==truth

    C=len(np.unique(truth))
    for j in range(32):
        key='PDV'+str(j)
        final=decisions(r128,key)
        for i,view in enumerate([*VIEWS,'six']):
            ix=slice(i,i+1) if i<7 else slice(1,None)
            src,dst=origin[ix],final[ix]
            target=np.broadcast_to(truth,src.shape)
            changed=src!=dst
            old=src==target
            new=dst==target
            for c in range(C):
                good=target==c
                def count(mask):
                    return int((changed&mask).sum())
                incoming=count(dst==c)
                outgoing=count(src==c)
                fixed=count(new&good)
                harmed=count(old&good)
                rows.append(dict(side=side,key=key,scene=view,tx=c,fix=fixed,harm=harmed,net=fixed-harmed,
                    clean_fix=count(new&good&clean[None]),clean_harm=count(old&good&clean[None]),
                    from_raw_ok=count(new&good&y[ix]),lost_raw_ok=count(old&good&y[ix]),
                    incoming=incoming,outgoing=outgoing,prior_count=int((src==c).sum()),
                    final_count=int((dst==c).sum()),fp_delta=incoming-outgoing-fixed+harmed,
                    wrong_reassigned=count(good&~new&~old)))
print(json.dumps(rows))
