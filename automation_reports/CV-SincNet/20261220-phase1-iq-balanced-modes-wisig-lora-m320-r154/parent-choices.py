"""After-scoring joint correctness table. Reuse only the completed rows, with no new inference."""
import sys,os,json
from pathlib import Path
import numpy as np

release,r98,r100,r107,r110,r111,r113,r114,r115,r117,r118,r120,r122,r123,r126,r127,r128,r130,r154=map(Path,sys.argv[1:20])
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(release))
from score import load,validate,VIEWS,SPLITS
from score_coordinate_seeds import HISTORY
from bindings import SIM
from predict import modes
sys.path.insert(0,str(SIM))
from experiments.pamf_lora_main.data import TARGET

cases=[(r117,'SIR1'),(r128,'PDV4'),(r128,'PDV12')]+[(r154,'BMR'+str(i)) for i in range(160)]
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
    other=y
    for i in range(160):
        key='BMR'+str(i)
        chosen=decisions(r154,key)
        baseline='raw'
        extra=chosen&~anchor&~other
        lost=~chosen&anchor&other
        take=chosen&~anchor&other
        drop=~chosen&anchor&~other
        for ix,v in enumerate([*VIEWS,'six']):
            sl=slice(ix,ix+1) if ix<7 else slice(1,None)
            def n(x):
                return int(x[sl].sum())
            fields=dict(n=n(anchor|~anchor),prior=n(anchor),possible=n(other&~anchor),first_only=n(anchor&~other),second_only=n(other&~anchor),
                        rescued=n(take),sacrificed=n(drop),both_missed_rescue=n(extra),both_hit_harm=n(lost),
                        gain_on_clean=n(chosen&~anchor&clean[None]),loss_on_clean=n(~chosen&anchor&clean[None]),
                        both_missed=n(~anchor&~other),both_hit=n(anchor&other),
                        raw_missed_too=n(extra&~y),raw_hit_too=n(lost&y),
                        clean_hit_both=n(anchor&other&clean[None]),clean_hit_loss=n(lost&clean[None]),
                        clean_hit_new=n(extra&clean[None]),
                        fix=n(chosen&~anchor),harm=n(~chosen&anchor))
            fields['net']=fields['fix']-fields['harm']
            assert fields['net']==fields['rescued']-fields['sacrificed']+fields['both_missed_rescue']-fields['both_hit_harm']
            rows.append(dict(side=side,key=key,first='PDV4',second=baseline,scene=v,**fields))
print(json.dumps(rows))
