"""After-scoring joint correctness table. Reuse only the completed rows, with no new inference."""
import sys,os,json
from pathlib import Path
import numpy as np

release,r98,r100,r107,r110,r111,r113,r114,r115,r117,r118,r120,r122,r123,r126,r127,r128,r130,r134,r142,r143,r144,r145,r146,r147=map(Path,sys.argv[1:26])
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(release))
from score import load,validate,VIEWS,SPLITS
from score_coordinate_seeds import HISTORY
from bindings import SIM
from predict import modes
sys.path.insert(0,str(SIM))
from experiments.pamf_lora_main.data import TARGET

cases=[(r117,'SIR1'),(r128,'PDV4'),(r128,'PDV12')]+[(r134,'FPE'+str(i)) for i in (12,13,14,15)]+[(r142,'IDR'+str(i)) for i in range(30)]+[(r143,'RFD'+str(i)) for i in range(48)]+[(r144,'NPR'+str(i)) for i in range(40,48)]+[(r145,'CKD'+str(i)) for i in range(40,48)]+[(r146,'CGE47')]+[(r147,'MCR'+str(i)) for i in range(64)]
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
    prev=decisions(r146,'CGE47')==truth[None]
    old_four=prior|raw_hit|native|detail
    current=[]
    for gen in range(8):
        now=[decisions(r147,'MCR'+str(gen*8+i)) for i in range(8)]
        for j in (0,1,2,3,6):
            z=now[j]
            assert ((z==base)|(z==raw[:,:,0])|(z==choices[0])|(z==choices[1])).all()
        assert ((now[5]==base)|(now[5]==now[4])).all()
        assert ((now[7]==now[6])|(now[7]==now[4])).all()
        current.append(np.stack(now)==truth[None,None])
    current=np.stack(current)
    any_fifth=current[:,4].any(0)
    any_routed=current[:,7].any(0)
    raw_solo=raw_hit&~prior&~generated
    base_solo=prior&~raw_hit&~generated
    for gen in range(8):
        fifth=current[gen,4]
        chosen=current[gen,7]
        guarded=current[gen,6]
        possible=old_four|fifth
        for index,scene in enumerate([*VIEWS,'six']):
            sl=slice(index,index+1) if index<7 else slice(1,None)
            def count(v):
                return int(v[sl].sum())
            for mode,hit in enumerate(current[gen]):
                key='MCR'+str(8*gen+mode)
                matched=current[gen][{2:0,5:4,6:3,7:6}.get(mode,mode)]
                row=dict(side=side,key=key,generator="MCR"+str(gen*8),code='ABCDEFGH'[mode],scene=scene,
                         n=count(prior|~prior),prior=count(prior),correct=count(hit),
                         fix=count(~prior&hit),harm=count(prior&~hit),
                         raw_total=count(raw_unique),raw_keep=count(raw_unique&hit),
                         raw_only=count(~prior&raw_hit),raw_saved=count(~prior&raw_hit&hit),
                         sacrificed=count(prior&~raw_hit&~hit),both_fix=count(~prior&~raw_hit&hit),
                         both_harm=count(prior&raw_hit&~hit),available=count(~prior&possible),
                         generated=count(~prior&~raw_hit&generated),lost_generated=count(~prior&~raw_hit&generated&~hit),
                         historic_miss=count(unresolved),new_hit=count(unresolved&hit),
                         old_only=count(~prior&~raw_hit&historic&hit),
                         native_only=count(~prior&~raw_hit&native&~detail&hit),
                         detail_only=count(~prior&~raw_hit&detail&~native&hit),
                         all_new=count(unresolved&generated),native_new=count(unresolved&native),
                         detail_new=count(unresolved&detail),preserved_new=count(unresolved&any_routed),
                         raw_any=count(raw_unique&generated),raw_routed=count(raw_unique&any_routed),
                         won_match=count(hit&~matched),lost_match=count(~hit&matched),
                         base_only=count(prior&~raw_hit),both_correct=count(prior&raw_hit),
                         both_wrong=count(~prior&~raw_hit),
                         conflict_net=count(~prior&raw_hit&hit)-count(prior&~raw_hit&~hit),
                         concordant_net=count(~prior&~raw_hit&hit)-count(prior&raw_hit&~hit),
                         sole_raw=count(raw_solo),sole_raw_hit=count(raw_solo&hit),
                         sole_base=count(base_solo),sole_base_harm=count(base_solo&~hit),
                         sole_native=count(~prior&~raw_hit&native&~detail),
                         sole_detail=count(~prior&~raw_hit&detail&~native),
                         original_four_failed=count(~old_four),extra_possible=count(~old_four&fifth),
                         extra_retained=count(~old_four&hit),any_extra=count(~old_four&any_fifth),
                         any_kept=count(~old_four&any_routed),remaining=count(~old_four&~fifth),
                         fifth_only_base_harm=count(base_solo&~fifth),
                         raw_unique_five=count(raw_solo&~fifth),raw_unique_five_hit=count(raw_solo&~fifth&hit),
                         extra_against_all_history=count(unresolved&~generated&fifth),
                         extra_against_all_kept=count(unresolved&~generated&hit),
                         h_g_won=count(chosen&~guarded),h_g_lost=count(~chosen&guarded),
                         vs_prev_fix=count(~prev&hit),vs_prev_harm=count(prev&~hit))
                assert row['fix']==row['raw_saved']+row['both_fix']
                assert row['both_fix']==row['new_hit']+row['old_only']
                assert row['harm']==row['sacrificed']+row['both_harm']
                assert row['fix']+row['prior']==row['correct']+row['harm']
                assert not count(hit&~possible)
                assert row['conflict_net']+row['concordant_net']==row['fix']-row['harm']
                assert row['base_only']+row['both_correct']+row['both_wrong']+row['raw_only']==row['n']
                if mode in (0,1,2,3,6):
                    assert row['extra_retained']==0
                if mode==4:
                    assert row['extra_retained']==row['extra_possible']
                assert row['extra_retained']<=row['extra_possible']
                rows.append(row)
print(json.dumps(rows))
