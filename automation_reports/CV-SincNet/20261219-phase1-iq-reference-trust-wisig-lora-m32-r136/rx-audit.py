"""After-scoring joint correctness table. Reuse only the completed rows, with no new inference."""
import sys,os,json
from pathlib import Path
import numpy as np

release,r98,r100,r107,r110,r111,r113,r114,r115,r117,r118,r120,r122,r123,r126,r127,r128,r130,r134,r136=map(Path,sys.argv[1:21])
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(release))
from score import load,validate,VIEWS,SPLITS
from score_coordinate_seeds import HISTORY
from bindings import SIM
from predict import modes
sys.path.insert(0,str(SIM))
from experiments.pamf_lora_main.data import TARGET

cases=[(r117,'SIR1'),(r128,'PDV4'),(r128,'PDV12')]+[(r134,'FPE'+str(i)) for i in (12,13,14,15)]+[(r136,'RLT'+str(i)) for i in range(16)]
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
    _,truth,info=load(ref,side,'AVP14',HISTORY/'official-target.zip' if side=='lora' else None)
    assert len(truth)==n
    def decisions(run,key):
        p,idx=validate(folder(run,key),side,key,groups)
        assert all(np.array_equal(ids[g],idx[g]) for g in ids)
        assert np.array_equal(raw[:,:,0],p[:,:,0])
        hit=p[:,:,modes(key).index('restored')]==truth[None]
        stats=json.loads((folder(run,key)/'metrics.json').read_text())['summary']
        for v,h in zip([*VIEWS,'six'],[*hit,hit[1:]],strict=True):
            assert int(h.sum())==stats[v]['restored']['correct']
        return p[:,:,modes(key).index("restored")]
    anchor=decisions(r128,"PDV4")
    family=[decisions(r134,'FPE'+str(j)) for j in (12,13,15)]
    parent=decisions(r134,"FPE14")
    positive=np.stack([z==truth[None] for z in family])
    base=anchor==truth[None]
    rx=info["rx"]
    for j in range(16):
        key='RLT'+str(j)
        chosen=decisions(r136,key)
        correct=chosen==truth[None]
        for receiver in np.unique(rx):
            inside=(rx==receiver)[None]
            lost=inside&base&~correct
            fixed=inside&~base&correct
            all_lost=inside&base&~positive.any(0)
            protected=all_lost&correct
            possible=inside&~base&positive.any(0)
            for scene,sl in [('six',slice(1,None)),('clean',slice(0,1)),('practical_low_suburban',slice(3,4)),('practical_low_urban',slice(6,7))]:
                def n(t):
                    return int(t[sl].sum())
                harm=n(lost)
                fix=n(fixed)
                rows.append(dict(side=side,key=key,scene=scene,rx=str(receiver),
                   n=int(inside.sum())*(6 if scene=='six' else 1),fix=fix,harm=harm,net=fix-harm,
                   prior=n(inside&base),restored=n(inside&correct),parent=n(inside&(parent==truth[None])),
                   all_lost=n(all_lost),protected=n(protected),possible=n(possible),
                   fix_forward=n(possible&correct),beyond_fix=n(fixed&~positive.any(0)),
                   beyond_harm=n(lost&positive.all(0)),
                   class_1_to_3=n(lost&(anchor==1)&(chosen==3)) if side=='wisig' else None,
                   class_3_to_1=n(fixed&(anchor==3)&(chosen==1)) if side=='wisig' else None))
print(json.dumps(rows))
