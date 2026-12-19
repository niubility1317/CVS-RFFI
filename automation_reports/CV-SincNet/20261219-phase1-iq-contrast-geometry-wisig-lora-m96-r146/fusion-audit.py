"""After-scoring joint correctness table. Reuse only the completed rows, with no new inference."""
import sys,os,json
from pathlib import Path
import numpy as np

release,r98,r100,r107,r110,r111,r113,r114,r115,r117,r118,r120,r122,r123,r126,r127,r128,r130,r134,r142,r143,r144,r145,r146=map(Path,sys.argv[1:25])
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(release))
from score import load,validate,VIEWS,SPLITS
from score_coordinate_seeds import HISTORY
from bindings import SIM
from predict import modes
sys.path.insert(0,str(SIM))
from experiments.pamf_lora_main.data import TARGET

cases=[(r117,'SIR1'),(r128,'PDV4'),(r128,'PDV12')]+[(r134,'FPE'+str(i)) for i in (12,13,14,15)]+[(r142,'IDR'+str(i)) for i in range(30)]+[(r143,'RFD'+str(i)) for i in range(48)]+[(r144,'NPR'+str(i)) for i in range(40,48)]+[(r145,'CKD'+str(i)) for i in range(40,48)]+[(r146,'CGE'+str(i)) for i in range(48)]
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
    raw_hit=raw[:,:,0]==truth[None]
    clean=raw[0,:,0]==truth
    full=[]
    governed=[]
    old=[]
    for gen in range(6):
        prior_arms=[decisions(r142,"IDR"+str(5*gen+i))==truth[None] for i in range(5)]
        full.append(np.stack(prior_arms[:3]).any(0))
        old.append(np.stack(prior_arms[3:]).any(0))
        governed.append(np.stack([decisions(r143,"RFD"+str(gen*8+i))==truth[None] for i in range(8)]).any(0))
    full=np.stack(full)
    governed=np.stack(governed)
    old=np.stack(old)
    f,g,o=[mask.any(0) for mask in (full,governed,old)]
    historic=f|g|o
    raw_unique=raw_hit&~prior&~historic
    unresolved=~raw_hit&~prior&~historic
    choices=[decisions(r144,'NPR'+str(40+i)) for i in range(2)]
    native,detail=[x==truth[None] for x in choices]
    native_any,detail_any=native,detail
    generated=native|detail
    ckd=[decisions(r145,'CKD'+str(40+i))==truth[None] for i in range(8)]
    previous=np.stack(ckd).any(0)
    local=ckd[7]
    current=[]
    for gen in range(6):
        now=[decisions(r146,'CGE'+str(gen*8+i)) for i in range(8)]
        for z in now:
            assert ((z==base)|(z==raw[:,:,0])|(z==choices[0])|(z==choices[1])).all()
        current.append(np.stack(now)==truth[None,None])
    current=np.stack(current)
    routed=current.any((0,1))
    for gen in range(6):
        pair=native|detail
        possible=pair|raw_hit
        for index,scene in enumerate([*VIEWS,'six']):
            sl=slice(index,index+1) if index<7 else slice(1,None)
            def count(v):
                return int(v[sl].sum())
            for mode,hit in enumerate(current[gen]):
                key='CGE'+str(8*gen+mode)
                matched=current[gen][{2:1,3:4,4:3,5:2,6:2,7:6}.get(mode,mode)]
                row=dict(side=side,key=key,generator="CGE"+str(gen*8),code='ABCDEFGH'[mode],scene=scene,
                         n=count(prior|~prior),prior=count(prior),correct=count(hit),
                         fix=count(~prior&hit),harm=count(prior&~hit),
                         raw_total=count(raw_unique),raw_keep=count(raw_unique&hit),
                         raw_only=count(~prior&raw_hit),raw_saved=count(~prior&raw_hit&hit),
                         sacrificed=count(prior&~raw_hit&~hit),both_fix=count(~prior&~raw_hit&hit),
                         both_harm=count(prior&raw_hit&~hit),available=count(~prior&possible),
                         generated=count(~prior&~raw_hit&pair),lost_generated=count(~prior&~raw_hit&pair&~hit),
                         historic_miss=count(unresolved),new_hit=count(unresolved&hit),
                         old_only=count(~prior&~raw_hit&historic&hit),
                         native_only=count(~prior&~raw_hit&native&~detail&hit),
                         detail_only=count(~prior&~raw_hit&detail&~native&hit),
                         all_new=count(unresolved&generated),native_new=count(unresolved&native_any),
                         detail_new=count(unresolved&detail_any),preserved_new=count(unresolved&routed),
                         raw_any=count(raw_unique&generated),raw_routed=count(raw_unique&routed),
                         raw_and_clean=count(raw_unique&clean[None]),raw_and_clean_saved=count(raw_unique&clean[None]&hit),
                         won_match=count(hit&~matched),lost_match=count(~hit&matched),
                         won_pd_only=count(prior&hit&~matched),lost_pd_only=count(prior&~hit&matched),
                         all_wrong=count(unresolved&~generated),old_gain=count(hit&~local),old_loss=count(~hit&local),
                         old_correct=count(local),old_new=count(unresolved&previous),
                         old_raw=count(raw_unique&previous),extra_new=count(unresolved&hit&~previous),
                         extra_raw=count(raw_unique&hit&~previous),
                         new_assess=count(unresolved&routed&~previous),lost_assess=count(unresolved&previous&~routed),
                         raw_assess=count(raw_unique&routed&~previous),lost_raw_assess=count(raw_unique&previous&~routed),
                         common_risky=count(prior&raw_hit&native&detail&~hit),
                         both_possible=count(~prior&~raw_hit&native&detail),
                         base_only=count(prior&~raw_hit),both_correct=count(prior&raw_hit),
                         both_wrong=count(~prior&~raw_hit),both_wrong_still=count(~prior&~raw_hit&~pair),
                         native_added=count(~prior&~raw_hit&native&~detail),detail_added=count(~prior&~raw_hit&detail&~native),
                         conflict_net=count(~prior&raw_hit&hit)-count(prior&~raw_hit&~hit),
                         concordant_net=count(~prior&~raw_hit&hit)-count(prior&raw_hit&~hit),
                         sole_raw=count(~prior&raw_hit&~pair),sole_raw_hit=count(~prior&raw_hit&~pair&hit),
                         sole_base=count(prior&~raw_hit&~pair),sole_base_harm=count(prior&~raw_hit&~pair&~hit),
                         ckd47_new=count(unresolved&local),ckd47_raw=count(raw_unique&local),
                         ckd47_conflict=count(~prior&raw_hit&local)-count(prior&~raw_hit&~local),
                         ckd47_concordant=count(~prior&~raw_hit&local)-count(prior&raw_hit&~local))
                assert row['fix']==row['raw_saved']+row['both_fix']
                assert row['both_fix']==row['new_hit']+row['old_only']
                assert row['harm']==row['sacrificed']+row['both_harm']
                assert row['fix']+row['prior']==row['correct']+row['harm']
                assert count(hit&~possible&~prior)==0
                assert row['common_risky']==0 and row['correct']-row['old_correct']==row['old_gain']-row['old_loss']
                assert row['conflict_net']+row['concordant_net']==row['fix']-row['harm']
                assert row['base_only']+row['both_correct']+row['both_wrong']+row['raw_only']==row['n']
                assert row['generated']==row['native_added']+row['detail_added']+row['both_possible']
                rows.append(row)
print(json.dumps(rows))
