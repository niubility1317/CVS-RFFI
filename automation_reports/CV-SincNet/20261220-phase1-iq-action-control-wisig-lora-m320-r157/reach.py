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
    history=np.stack([decisions(r156,'DSR'+str(i))==truth[None] for i in range(160)])
    current=np.stack([decisions(r157,'AXC'+str(i))==truth[None] for i in range(160)])
    old=history.any(0)
    unseen=~(raw_ok|prior|old)
    for name,block in [('R156',history),('R157',current),('A-D',current.reshape(8,20,7,n)[:,:4]),
                       ('E-P',current.reshape(8,20,7,n)[:,4:16]),('Q-T',current.reshape(8,20,7,n)[:,16:]),
                       *[(c,current[i::20]) for i,c in enumerate('ABCDEFGHIJKLMNOPQRST')]]:
        hits=block.reshape(-1,len(VIEWS),n)
        total=len(hits)
        k=hits.sum(0)
        for ix,v in enumerate([*VIEWS,'six']):
            sl=slice(ix,ix+1) if ix<len(VIEWS) else slice(1,None)
            for label,mask in [('all',np.ones_like(prior)),('clean_hit',np.broadcast_to(clean_ok,prior.shape)),
                               ('clean_miss',np.broadcast_to(~clean_ok,prior.shape))]:
                def count(a):
                    return int((a&mask)[sl].sum())
                def freq(a):
                    return int((k*a*mask)[sl].sum())
                raw_miss=~raw_ok&~prior
                exposed=prior&(k<total)
                fixed=~prior&(k>0)
                row=dict(side=side,arm=name,models=total,scene=v,reference=label,n=count(mask),prior=count(prior),
                         prior_miss=count(~prior),either_fix=count(fixed),ever_harm=count(exposed),
                         often_fix=count(fixed&(2*k>total)),often_harm=count(exposed&(2*k<total)),
                         all_fix=count(~prior&(k==total)),all_harm=count(prior&(k==0)),
                         missed_both=count(raw_miss),covered=count(raw_miss&(k>0)),
                         never_covered=count(raw_miss&(k==0)),old_covered=count(raw_miss&old),
                         new=count(unseen&(k>0)),new_one=count(unseen&(k==1)),
                         new_often=count(unseen&(2*k>total)),dropped=count(raw_miss&old&(k==0)),
                         correct=freq(mask),fix=freq(~prior),harm=count(prior)*total-freq(prior),
                         save_both=freq(raw_miss),save_new=freq(unseen))
                assert row['covered']==row['new']+row['old_covered']-row['dropped']
                assert row['correct']==row['prior']*total+row['fix']-row['harm']
                assert row['missed_both']==row['covered']+row['never_covered']
                rows.append(row)
print(json.dumps(rows,allow_nan=False))
