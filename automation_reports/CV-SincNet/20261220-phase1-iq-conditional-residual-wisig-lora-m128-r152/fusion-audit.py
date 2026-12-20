"""After-scoring joint correctness table. Reuse only the completed rows, with no new inference."""
import sys,os,json
from pathlib import Path
import numpy as np

release,r98,r100,r107,r110,r111,r113,r114,r115,r117,r118,r120,r122,r123,r126,r127,r128,r130,r134,r142,r143,r144,r145,r146,r147,r148,r149,r150,r151,r152=map(Path,sys.argv[1:31])
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(release))
from score import load,validate,VIEWS,SPLITS
from score_coordinate_seeds import HISTORY
from bindings import SIM
from predict import modes
sys.path.insert(0,str(SIM))
from experiments.pamf_lora_main.data import TARGET

cases=[(r117,'SIR1'),(r128,'PDV4'),(r128,'PDV12')]+[(r134,'FPE'+str(i)) for i in (12,13,14,15)]+[(r142,'IDR'+str(i)) for i in range(30)]+[(r143,'RFD'+str(i)) for i in range(48)]+[(r144,'NPR'+str(i)) for i in range(40,48)]+[(r145,'CKD'+str(i)) for i in range(40,48)]+[(r146,'CGE47')]+[(r147,'MCR'+str(i)) for i in (60,63)]+[(r148,'DPC63')]+[(r149,'LCF1'),(r149,'LCF59')]+[(r150,'CPK'+str(i)) for i in range(64)]+[(r151,'WAC'+str(i)) for i in range(64)]+[(r152,'CNR'+str(i)) for i in range(64)]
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
    legacy=[decisions(r144,'NPR'+str(40+j))==truth[None] for j in (0,1)]
    old_four=prior|raw_hit|legacy[0]|legacy[1]
    old_five=old_four|(decisions(r147,'MCR60')==truth[None])
    before=decisions(r149,'LCF1')==truth[None]
    predictions=[]
    for g in range(8):
        now=[decisions(r152,'CNR'+str(8*g+j)) for j in range(8)]
        predictions.append(np.stack(now)==truth[None,None])
    current=np.stack(predictions)
    any_new=current.any((0,1))
    any_h=current[:,7].any(0)
    for gen in range(8):
        plain,split,joint,weighted,paired,novel,cal,safe=current[gen]
        fixed=current[gen,:5].any(0)
        adapters=current[gen,5:].any(0)
        previous=np.stack([decisions(r151,'WAC'+str(8*gen+j))==truth[None] for j in range(8)])
        previous_any=previous.any(0)
        previous_miss=~prior&~raw_hit&~previous_any
        generated=fixed|adapters
        possible=generated|raw_hit|prior
        only_raw=raw_hit&~generated&~prior
        only_base=prior&~generated&~raw_hit
        for index,scene in enumerate([*VIEWS,'six']):
            sl=slice(index,index+1) if index<7 else slice(1,None)
            def count(v):
                return int(v[sl].sum())
            for mode,hit in enumerate(current[gen]):
                key='CNR'+str(8*gen+mode)
                matched=previous[0] if not mode else current[gen][{1:0,2:0,3:0,4:0,5:4,6:4,7:4}[mode]]
                row=dict(side=side,key=key,generator="CNR"+str(gen*8),code='ABCDEFGH'[mode],scene=scene,
                         n=count(prior|~prior),prior=count(prior),correct=count(hit),
                         fix=count(~prior&hit),harm=count(prior&~hit),
                         raw_total=count(raw_unique),raw_keep=count(raw_unique&hit),
                         raw_only=count(~prior&raw_hit),raw_saved=count(~prior&raw_hit&hit),
                         sacrificed=count(prior&~raw_hit&~hit),both_fix=count(~prior&~raw_hit&hit),
                         both_harm=count(prior&raw_hit&~hit),available=count(~prior&possible),
                         generated=count(~prior&~raw_hit&generated),lost_generated=count(~prior&~raw_hit&generated&~hit),
                         historic_miss=count(unresolved),new_hit=count(unresolved&hit),
                         old_only=count(~prior&~raw_hit&historic&hit),
                         all_new=count(unresolved&generated),preserved_new=count(unresolved&any_h),
                         raw_any=count(raw_unique&generated),raw_routed=count(raw_unique&any_h),
                         won_match=count(hit&~matched),lost_match=count(~hit&matched),
                         base_only=count(prior&~raw_hit),both_correct=count(prior&raw_hit),both_wrong=count(~prior&~raw_hit),
                         conflict_net=count(~prior&raw_hit&hit)-count(prior&~raw_hit&~hit),
                         concordant_net=count(~prior&~raw_hit&hit)-count(prior&raw_hit&~hit),
                         sole_raw=count(only_raw),sole_raw_hit=count(only_raw&hit),
                         sole_base=count(only_base),sole_base_harm=count(only_base&~hit),
                         original_four_failed=count(~old_four),extra_possible=count(~old_four&generated),
                         extra_retained=count(~old_four&hit),any_extra=count(~old_four&any_new),
                         any_kept=count(~old_four&any_h),remaining=count(~possible),
                         prior_five_failed=count(~old_five),beyond_five=count(~old_five&generated),
                         beyond_five_hit=count(~old_five&hit),
                         fixed_hit=count(~prior&~raw_hit&fixed),
                         fusion_unique=count(~prior&~raw_hit&~fixed&adapters),
                         fusion_retained=count(~prior&~raw_hit&~fixed&adapters&hit),
                         h_only=count(~prior&~raw_hit&~fixed&~novel&~cal&safe),
                         g_only=count(~prior&~raw_hit&~fixed&~novel&cal&~safe),
                         previous_miss=count(previous_miss),
                         combined_unique=count(previous_miss&generated),
                         combined_retained=count(previous_miss&hit),
                         residual_only=count(previous_miss&~fixed&adapters),
                         residual_kept=count(previous_miss&~fixed&adapters&hit),
                         wac_a_won=count(hit&~previous[0]),wac_a_lost=count(~hit&previous[0]),
                         wac_e_won=count(hit&~previous[4]),wac_e_lost=count(~hit&previous[4]),
                         wac_f_won=count(hit&~previous[5]),wac_f_lost=count(~hit&previous[5]),
                         prior_any_lost=count(~prior&~raw_hit&previous_any&~generated),
                         h_g_won=count(safe&~cal),h_g_lost=count(~safe&cal),
                         vs_prev_fix=count(~before&hit),vs_prev_harm=count(before&~hit))
                assert row['generated']==row['fixed_hit']+row['fusion_unique']
                assert row['fix']==row['raw_saved']+row['both_fix']
                assert row['both_fix']==row['new_hit']+row['old_only']
                assert row['harm']==row['sacrificed']+row['both_harm']
                assert row['fix']+row['prior']==row['correct']+row['harm']
                assert not count(hit&~possible)
                assert row['conflict_net']+row['concordant_net']==row['fix']-row['harm']
                assert row['base_only']+row['both_correct']+row['both_wrong']+row['raw_only']==row['n']
                assert row['extra_retained']<=row['extra_possible'] and row['beyond_five_hit']<=row['beyond_five']
                rows.append(row)
print(json.dumps(rows))
