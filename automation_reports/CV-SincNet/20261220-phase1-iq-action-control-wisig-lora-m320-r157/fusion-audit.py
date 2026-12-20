"""After-scoring joint correctness table. Reuse only the completed rows, with no new inference."""
import sys,os,json
from pathlib import Path
import numpy as np

release,r98,r100,r107,r110,r111,r113,r114,r115,r117,r118,r120,r122,r123,r126,r127,r128,r130,r152,r156,r157=map(Path,sys.argv[1:22])
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(release))
from score import load,validate,VIEWS,SPLITS
from score_coordinate_seeds import HISTORY
from bindings import SIM
from predict import modes
sys.path.insert(0,str(SIM))
from experiments.pamf_lora_main.data import TARGET

cases=[(r117,'SIR1'),(r128,'PDV4'),(r128,'PDV12')]+[(r152,'CNR'+str(i)) for i in range(64)]+[(r156,'DSR'+str(i)) for i in range(160)]+[(r157,'AXC'+str(i)) for i in range(160)]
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
        return p[:,:,modes(key).index("restored")].astype(np.int64)
    prior=decisions(r128,'PDV4')==truth[None]
    raw_ok=raw[:,:,0]==truth[None]
    clean_ok=raw[0,:,0]==truth
    for g in range(8):
        cnr=np.stack([decisions(r152,'CNR'+str(8*g+i))==truth[None] for i in range(8)])
        before=np.stack([decisions(r156,'DSR'+str(20*g+i))==truth[None] for i in range(20)])
        current=np.stack([decisions(r157,'AXC'+str(20*g+i))==truth[None] for i in range(20)])
        old=before.any(0)
        recent=current.any(0)
        all_miss=~prior&~raw_ok
        new=recent&all_miss&~old
        base_only=prior&~raw_ok
        raw_only=~prior&raw_ok
        freq=current[:4].any(0)
        potential=~prior&current[:3].any(0)
        robust=prior&current[:3].all(0)
        projection=current[4:16].any(0)
        wide=current[16:].any(0)
        for i,hit in enumerate(current):
            code='ABCDEFGHIJKLMNOPQRST'[i]
            key='AXC'+str(20*g+i)
            tag=('mA','A','A','A','A','E','F','F','H','I','J','J','J','M','N','O','P','P','P','P')[i]
            number='ABCDEFGHIJKLMNOPQRST'.index(tag[-1])
            if tag[0]=='m':
                ref_hit=before[number];matched='DSR'+str(20*g+number)
            elif tag[0]=='c':
                ref_hit=cnr[number];matched='CNR'+str(8*g+number)
            else:
                ref_hit=current[number];matched='AXC'+str(20*g+number)
            for j,scene in enumerate([*VIEWS,'six']):
                sl=slice(j,j+1) if j<7 else slice(1,None)
                def n(mask):
                    return int(mask[sl].sum())
                fix=~prior&hit
                harm=prior&~hit
                gained=hit&~ref_hit
                lost=ref_hit&~hit
                row=dict(side=side,key=key,generator='CPK'+str(g*8),code=code,scene=scene,matched=matched,
                         n=hit[sl].size,prior=n(prior),correct=n(hit),fix=n(fix),harm=n(harm),
                         potential=n(potential),captured=n(potential&hit),outside=n(fix&~potential),
                         missed=n(potential&~hit),robust=n(robust),broken=n(robust&~hit),
                         risk=n(prior&~robust),risk_loss=n(harm&~robust),
                         raw_only=n(raw_only),raw_saved=n(raw_only&hit),
                         base_only=n(base_only),sacrificed=n(base_only&~hit),
                         both_correct=n(prior&raw_ok),both_wrong=n(all_miss),
                         both_fix=n(all_miss&hit),both_harm=n(prior&raw_ok&~hit),
                         conflict_net=n(raw_only&hit)-n(base_only&~hit),
                         concordant_net=n(all_miss&hit)-n(prior&raw_ok&~hit),
                         clean_hit_net=n(fix&clean_ok)-n(harm&clean_ok),
                         clean_miss_net=n(fix&~clean_ok)-n(harm&~clean_ok),
                         generated=n(all_miss&recent),old_coverage=n(all_miss&old),
                         new_coverage=n(new),retained=n(new&hit),dropped=n(all_miss&old&~recent),
                         fixed_only=n(new&freq&~projection&~wide),policy_only=n(new&projection&~freq&~wide),
                         revised_only=n(new&wide&~freq&~projection),revised_kept=n(new&wide&~freq&~projection&hit),
                         won_match=n(gained),lost_match=n(lost),
                         prior_error_fixed=n(gained&~prior),prior_error_gone=n(lost&~prior),
                         prior_hit_recaptured=n(gained&prior),prior_hit_damaged=n(lost&prior),
                         net=n(fix)-n(harm))
                assert row['correct']==row['prior']+row['net']
                assert row['conflict_net']+row['concordant_net']==row['net']==row['clean_hit_net']+row['clean_miss_net']
                assert row['won_match']-row['lost_match']==n(hit)-n(ref_hit)
                assert row['generated']==row['old_coverage']+row['new_coverage']-row['dropped']
                assert row['captured']+row['outside']==row['fix'] and row['broken']+row['risk_loss']==row['harm']
                assert row['potential']==row['captured']+row['missed']
                rows.append(row)
print(json.dumps(rows,allow_nan=False))
