"""After-scoring joint correctness table. Reuse only the completed rows, with no new inference."""
import sys,os,json
from pathlib import Path
import numpy as np

release,r98,r100,r107,r110,r111,r113,r114,r115,r117,r118,r120,r122,r123,r126,r127,r128,r130,r134,r135,r136,r153=map(Path,sys.argv[1:23])
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(release))
from score import load,validate,VIEWS,SPLITS
from score_coordinate_seeds import HISTORY
from bindings import SIM
from predict import modes
sys.path.insert(0,str(SIM))
from experiments.pamf_lora_main.data import TARGET

cases=[(r117,'SIR1'),(r128,'PDV4'),(r128,'PDV12')]+[(r134,'FPE'+str(i)) for i in (12,13,14,15)]+[(r135,'MTR'+str(i)) for i in range(12,16)]+[(r136,'RLT'+str(i)) for i in range(16)]+[(r153,'MRL'+str(i)) for i in range(160)]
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
    anchor=decisions(r128,'PDV4')[1:]
    wrong=clean!=truth
    same=(anchor==clean[None]).sum(0)
    direct=raw[1:,:,0]==truth[None]
    fpe=np.stack([decisions(r134,'FPE'+str(j))[1:]==truth[None] for j in [12,13,15]])
    old=decisions(r135,'MTR14')[1:]==truth[None]
    chosen=decisions(r136,'RLT14')[1:]==truth[None]
    tested=np.stack([decisions(r136,'RLT'+str(i))[1:]==truth[None] for i in range(16)])
    new=np.stack([decisions(r153,'MRL'+str(i))[1:]==truth[None] for i in range(160)])
    for valid,group in [(True,'clean_miss'),(False,'clean_hit')]:
        for k in range(7):
            subset=(wrong==valid)&(same==k)
            def n(v):
                return int((v&subset).sum())
            def at_least_once(v):
                return n(v.any(0))
            miss=anchor!=truth[None]
            possible=fpe.any(0)|tested.any(0)|old
            for idx,arm in enumerate(new):
                rows.append(dict(side=side,key='MRL'+str(idx),group=group,support=k,packets=n(np.ones_like(wrong)),
                  fix=n(arm&miss),harm=n(~arm&~miss),raw_saved=n(arm&miss&direct),raw_exclusive_saved=n(arm&miss&direct&~possible),
                  new_saved=n(arm&miss&~direct&~possible),unique_saved=n(new.any(0)&miss&direct&~possible),
                  packets_fixed=at_least_once(arm&miss),packets_harmed=at_least_once(~arm&~miss),
                  raw_exclusive_right=n(miss&direct&~possible),raw_both_harmed=n(~arm&direct&~miss),
                  observations_missed=n(miss),observations_raw_right=n(miss&direct),
                  observations_fpe_right=n(miss&fpe.any(0)),observations_old_right=n(miss&old),
                  observations_rlt14_right=n(miss&chosen),observations_any_rlt=n(miss&tested.any(0)),
                  observations_raw_only=n(miss&direct&~possible),observations_missed_by_all=n(miss&~direct&~possible),
                  packets_raw_right=at_least_once(miss&direct),packets_fpe_right=at_least_once(miss&fpe.any(0)),
                  packets_mtr14_right=at_least_once(miss&old),packets_rlt14_right=at_least_once(miss&chosen),
                  packets_any_rlt=at_least_once(miss&tested.any(0)),packets_any_edit=at_least_once(miss&possible),
                  packets_raw_only=at_least_once(miss&direct&~possible),
                  packets_no_hits=n(~(direct|possible|~miss).any(0))))
print(json.dumps(rows))
