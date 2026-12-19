"""After-scoring joint correctness table. Reuse only the completed rows, with no new inference."""
import sys,os,json
from pathlib import Path
import numpy as np

release,r98,r100,r107,r110,r111,r113,r114,r115,r117,r118,r120,r122,r123,r126,r127,r128,r130,r134,r135,r136=map(Path,sys.argv[1:22])
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(release))
from score import load,validate,VIEWS,SPLITS
from score_coordinate_seeds import HISTORY
from bindings import SIM
from predict import modes
sys.path.insert(0,str(SIM))
from experiments.pamf_lora_main.data import TARGET

cases=[(r117,'SIR1'),(r128,'PDV4'),(r128,'PDV12')]+[(r134,'FPE'+str(i)) for i in (12,13,14,15)]+[(r135,'MTR'+str(i)) for i in range(12,16)]+[(r136,'RLT'+str(i)) for i in range(16)]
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
    anchor=decisions(r128,"PDV4")[1:]
    clean=raw[0,:,0]
    right=clean==truth
    count=(anchor==clean[None]).astype(np.int32)
    support=count.sum(0,keepdims=True)-count
    originals={j:decisions(r135,'MTR'+str(12+j))[1:] for j in range(4)}
    for i in range(16):
        key="RLT"+str(i)
        before=originals[i%4]
        after=decisions(r136,key)[1:]
        old=before==truth[None]
        new=after==truth[None]
        base=anchor==truth[None]
        for n0 in range(6):
            take=support==n0
            def n(z):
                return int((take&z).sum())
            rows.append(dict(side=side,key=key,reference='MTR'+str(12+i%4),support=n0,n=int(take.sum()),
                        clean_miss=n(~right[None]),base_correct=n(base),before=n(old),after=n(new),
                        fix=n(~old&new),harm=n(old&~new),net=n(new)-n(old),
                        net_clean_hit=n(new&right[None])-n(old&right[None]),
                        net_clean_miss=n(new&~right[None])-n(old&~right[None]),
                        agree_before=n(before==clean[None]),agree_after=n(after==clean[None]),
                        wrong_teacher_in=n(old&~new&(after==clean[None])),
                        wrong_teacher_out=n(new&~old&(before==clean[None])),
                        pdv_wrong_to_ref=n(base&~new&(after==clean[None])),
                        pdv_against_ref=n(new&~base&(anchor==clean[None])),
                        pdv_compared_mtr_in=n(base&~old&(before==clean[None])),
                        pdv_compared_mtr_out=n(old&~base&(anchor==clean[None]))))
print(json.dumps(rows))
