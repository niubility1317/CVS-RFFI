"""After-scoring joint correctness table. Reuse only the completed rows, with no new inference."""
import sys,os,json
from pathlib import Path
import numpy as np

release,r98,r100,r107,r110,r111,r113,r114,r115,r117,r118,r120,r122,r123,r126,r127,r128,r130,r134,r142,r143=map(Path,sys.argv[1:22])
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(release))
from score import load,validate,VIEWS,SPLITS
from score_coordinate_seeds import HISTORY
from bindings import SIM
from predict import modes
sys.path.insert(0,str(SIM))
from experiments.pamf_lora_main.data import TARGET

cases=[(r117,'SIR1'),(r128,'PDV4'),(r128,'PDV12')]+[(r134,'FPE'+str(i)) for i in (12,13,14,15)]+[(r142,'IDR'+str(i)) for i in range(30)]+[(r143,'RFD'+str(i)) for i in range(48)]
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
    base=decisions(r128,"PDV4")
    prior=base==truth[None]
    for gen in range(6):
        spectral,local,joint,common,old=[decisions(r142,"IDR"+str(5*gen+i))==truth[None] for i in range(5)]
        edits=spectral|local|joint
        current=[decisions(r143,'RFD'+str(gen*8+i))==truth[None] for i in range(8)]
        any_hit=np.stack(current).any(0)
        for rule,hit in enumerate(current):
            key='RFD'+str(gen*8+rule)
            for ix,scene in enumerate([*VIEWS,'six']):
                sl=slice(ix,ix+1) if ix<7 else slice(1,None)
                def count(mask):
                    return int(mask[sl].sum())
                rec=dict(side=side,key=key,generator='IDR'+str(gen*5),code="ABCDEFGH"[rule],scene=scene,
                    n=count(prior|~prior),prior=count(prior),correct=count(hit),
                    fix=count(hit&~prior),harm=count(~hit&prior),available=count(edits&~prior),
                    retained=count(edits&~prior&hit),novel=count(~edits&~prior&hit),
                    common_harm=count(prior&~hit&spectral&local&joint),
                    policy_union=count(any_hit&~prior),all_wrong=count(~prior&~edits&~old&~common&~any_hit),
                    lost_joint=count(~prior&joint&~hit),protected=count(prior&~joint&hit),
                    gain_old=count(hit&~old),loss_old=count(~hit&old),
                    gain_strict=count(hit&~current[2]),loss_strict=count(~hit&current[2]),
                    gain_base=count(hit&~current[0]),loss_base=count(~hit&current[0]))
                assert rec['fix']+rec['prior']==rec['harm']+rec['correct']
                assert rec['retained']+rec['novel']==rec['fix']
                assert rec['gain_old']-rec['loss_old']==rec['correct']-count(old)
                rows.append(rec)
print(json.dumps(rows))
