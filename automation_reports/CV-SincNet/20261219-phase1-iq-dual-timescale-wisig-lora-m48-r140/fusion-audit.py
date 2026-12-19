"""After-scoring joint correctness table. Reuse only the completed rows, with no new inference."""
import sys,os,json
from pathlib import Path
import numpy as np

release,r98,r100,r107,r110,r111,r113,r114,r115,r117,r118,r120,r122,r123,r126,r127,r128,r130,r134,r140=map(Path,sys.argv[1:21])
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(release))
from score import load,validate,VIEWS,SPLITS
from score_coordinate_seeds import HISTORY
from bindings import SIM
from predict import modes
sys.path.insert(0,str(SIM))
from experiments.pamf_lora_main.data import TARGET

cases=[(r117,'SIR1'),(r128,'PDV4'),(r128,'PDV12')]+[(r134,'FPE'+str(i)) for i in (12,13,14,15)]+[(r140,'DTS'+str(i)) for i in range(24)]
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
    for lead in range(0,24,4):
        y,d,c,h=[decisions(r140,'DTS'+str(i)) for i in range(lead,lead+4)]
        a,b,joined,strict=[p==truth[None] for p in (y,d,c,h)]
        # The two restricted policies both retain abstention. Measure their actual decisions.
        for ix,scene in enumerate([*VIEWS,"six"]):
            sl=slice(ix,ix+1) if ix<7 else slice(1,None)
            def count(mask):
                return int(mask[sl].sum())
            raw_only=a&~b
            detail_only=b&~a
            eligible=~prior&(a|b)
            exposed=prior&~(a&b)
            result=dict(side=side,group='DTS'+str(lead),key='DTS'+str(lead+2),scene=scene,
                raw_only=count(raw_only),chose_raw_right=count(raw_only&joined),
                detail_only=count(detail_only),chose_detail_right=count(detail_only&joined),
                raw_improved=count(~prior&raw_only),raw_sacrificed=count(prior&detail_only),
                detail_improved=count(~prior&detail_only),detail_sacrificed=count(prior&raw_only),
                both_fix=count(~prior&a&b),both_harm=count(prior&~a&~b),
                can_fix=count(eligible),got_fix=count(~prior&joined),at_risk=count(exposed),
                harm=count(prior&~joined),neither_prediction=count((c!=y)&(c!=d)),
                lost_available=count(eligible&~joined),chose_harm=count(prior&~joined&(a|b)),
                strict_rescue=count(~joined&strict),strict_damage=count(joined&~strict),
                strict_returns=count(~joined&strict&prior),strict_alternate=count(~joined&strict&~prior),
                strict_wasted=count(joined&~strict&~prior),strict_new_harm=count(joined&~strict&prior),
                strict_fix=count(~prior&strict),strict_harm=count(prior&~strict))
            assert result['strict_rescue']-result['strict_damage']==result['strict_fix']-result['strict_harm']-result['got_fix']+result['harm']
            rows.append(result)
print(json.dumps(rows))
