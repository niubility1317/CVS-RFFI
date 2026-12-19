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
    clean=raw[0,:,0]
    wrong=clean!=truth
    anchor=decisions(r128,'PDV4')[1:]
    same=(anchor==clean[None]).sum(0)
    before=decisions(r135,"MTR14")[1:]
    after=decisions(r136,"RLT14")[1:]
    for g in range(7):
        subset=same==g
        def count(v):
            return int((v&subset).sum())
        def changes(z):
            return count(z==truth[None])-count(anchor==truth[None])
        rows.append(dict(side=side,support=g,n=int(subset.sum()),clean_miss=count(wrong),
            ever_right=count(wrong&(anchor==truth[None]).any(0)),
            mostly_right=count(wrong&((anchor==truth[None]).sum(0)>=4)),
            never_right=count(wrong&~(anchor==truth[None]).any(0)),
            original_wrong_followed=count(wrong[None]&(anchor==clean[None])),
            mtr_net=changes(before),rlt_net=changes(after),net_delta=changes(after)-changes(before),
            mtr_harm_to_ref=count((anchor==truth[None])&wrong[None]&(before==clean[None])),
            rlt_harm_to_ref=count((anchor==truth[None])&wrong[None]&(after==clean[None]))))
print(json.dumps(rows))
