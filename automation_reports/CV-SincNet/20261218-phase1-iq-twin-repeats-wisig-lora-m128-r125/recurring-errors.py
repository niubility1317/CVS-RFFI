"""After-scoring joint correctness table. Reuse only the completed rows, with no new inference."""
import sys,os,json
from pathlib import Path
import numpy as np

release,r98,r100,r107,r110,r111,r113,r114,r115,r117,r118,r120,r122,r123,r125=map(Path,sys.argv[1:16])
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(release))
from score import load,validate,VIEWS,SPLITS
from score_coordinate_seeds import HISTORY
from bindings import SIM
from predict import modes
sys.path.insert(0,str(SIM))
from experiments.pamf_lora_main.data import TARGET

cases=[(r117,'SIR1'),(r122,'GPR22')]+[(r125,'TRP'+str(i)) for i in range(64)]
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
    _,truth,_=load(ref,side,'AVP14',HISTORY/'official-target.zip' if side=='lora' else None)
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
    origin=decisions(r117,"SIR1")
    y=raw[:,:,0]==truth[None]
    clean=raw[0,:,0]==truth

    gpr=decisions(r122,'GPR22')
    for j in range(32):
        name='TWP'+str(j)
        out=np.stack([decisions(r123,name),decisions(r125,'TRP'+str(j)),decisions(r125,'TRP'+str(j+32))])
        disagree=(out!=out[:1]).any(0)
        stable=~disagree
        correct=(out==truth[None,None]).sum(0)
        for label,base in [('SIR1',origin),('GPR22',gpr)]:
            before=base==truth[None]
            allfix=~before&(correct==3)
            allharm=before&(correct==0)
            stable_change=stable&(base!=out[0])
            c=len(np.unique(truth))
            for i,v in enumerate([*VIEWS,'six']):
                sl=slice(i,i+1) if i<7 else slice(1,None)
                def total(a):
                    return int(a[sl].sum())
                f=allfix[sl]
                h=allharm[sl]
                change=stable_change[sl]
                a=base[sl][change]
                z=out[0,sl][change]
                mat=np.bincount(a*c+z,minlength=c*c).reshape(c,c)
                u,w=np.unravel_index(mat.argmax(),mat.shape)
                flags=change&(base[sl]==u)&(out[0,sl]==w)
                rows.append(dict(side=side,key=name,reference=label,scene=v,n=int(change.size),
                      any_disagree=total(disagree),any_repair=total(~before&(correct>0)),
                      all_repair=total(allfix),all_harm=total(allharm),any_harm=total(before&(correct<3)),
                      all_repair_clean=total(allfix&clean[None]),all_harm_clean=total(allharm&clean[None]),
                      stable_switch=int(change.sum()),switch_from=int(u),switch_to=int(w),
                      dominant=int(mat[u,w]),opposite=int(mat[w,u]),dominant_fix=int((flags&f).sum()),
                      dominant_loss=int((flags&h).sum()),dominant_loss_clean=int((flags&h&clean[None]).sum())))
print(json.dumps(rows))
