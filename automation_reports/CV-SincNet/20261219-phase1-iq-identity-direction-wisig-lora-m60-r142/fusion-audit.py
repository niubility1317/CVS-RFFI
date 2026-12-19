"""After-scoring joint correctness table. Reuse only the completed rows, with no new inference."""
import sys,os,json
from pathlib import Path
import numpy as np

release,r98,r100,r107,r110,r111,r113,r114,r115,r117,r118,r120,r122,r123,r126,r127,r128,r130,r134,r142=map(Path,sys.argv[1:21])
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(release))
from score import load,validate,VIEWS,SPLITS
from score_coordinate_seeds import HISTORY
from bindings import SIM
from predict import modes
sys.path.insert(0,str(SIM))
from experiments.pamf_lora_main.data import TARGET

cases=[(r117,'SIR1'),(r128,'PDV4'),(r128,'PDV12')]+[(r134,'FPE'+str(i)) for i in (12,13,14,15)]+[(r142,'IDR'+str(i)) for i in range(30)]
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
    for lead in range(0,30,5):
        y,d,c,g,h=[decisions(r142,'IDR'+str(i)) for i in range(lead,lead+5)]
        a,b,joined,scalar,strict=[p==truth[None] for p in (y,d,c,g,h)]
        for ix,scene in enumerate([*VIEWS,'six']):
            sl=slice(ix,ix+1) if ix<7 else slice(1,None)
            def n(mask):
                return int(mask[sl].sum())
            row=dict(side=side,lead='IDR'+str(lead),scene=scene,n=n(prior|~prior),prior=n(prior),
                spectral=n(a),local=n(b),joint=n(joined),common=n(scalar),common_fix=n(scalar&~prior),common_harm=n(~scalar&prior),separate_gain=n(strict&~scalar),separate_loss=n(~strict&scalar),separate_gain_new=n(strict&~scalar&~prior),separate_loss_new=n(~strict&scalar&~prior),common_novel=n(scalar&~a&~b&~prior),common_destroyed=n(~scalar&a&b&prior),common_missed=n(~scalar&(a|b|joined)&~prior),protected=n(strict),
                spectral_fix=n(a&~prior),spectral_harm=n(prior&~a),
                local_fix=n(b&~prior),local_harm=n(prior&~b),
                spectral_only=n(a&~b),local_only=n(b&~a),
                spectral_retained=n(a&~b&joined),local_retained=n(b&~a&joined),
                both_miss=n(~a&~b),both_correct=n(a&b),
                created=n(joined&~a&~b),destroyed=n(~joined&a&b),
                novel=n(joined&~a&~b&~prior),joint_damage=n(~joined&a&b&prior),
                joint_fix=n(joined&~prior),joint_harm=n(~joined&prior),
                protected_fix=n(strict&~prior),protected_harm=n(~strict&prior),
                guard_fix=n(strict&~joined),guard_harm=n(~strict&joined),
                prior_return=n(strict&~joined&prior),new_guard_fix=n(strict&~joined&~prior),
                lost_gain=n(~strict&joined&~prior),guard_extra_harm=n(~strict&joined&prior),
                protected_novel=n(strict&~a&~b&~prior),protected_destroyed=n(~strict&a&b&prior),
                available=n((a|b|joined)&~prior),missed_available=n(~strict&(a|b|joined)&~prior),
                common_error=n(~prior&~a&~b&~joined&~scalar&~strict),
                all_harmed=n(prior&~a&~b&~joined),all_restored=n(prior&~a&~b&~joined&strict))
            for item in ('spectral','local','joint','common','protected'):
                assert row[item]-row['prior']==row[item+'_fix']-row[item+'_harm']
            assert row['guard_fix']-row['guard_harm']==row['protected']-row['joint']
            assert row['protected_fix']==row['available']-row['missed_available']+n(strict&~a&~b&~joined&~prior)
            rows.append(row)
print(json.dumps(rows))
