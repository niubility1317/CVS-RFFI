"""After-scoring joint correctness table. Reuse only the completed rows, with no new inference."""
import sys,os,json
from pathlib import Path
import numpy as np

release,r98,r100,r107,r110,r111,r113,r114,r115,r117,r118,r120,r122,r123,r126,r127,r128,r130,r152,r153,r154=map(Path,sys.argv[1:22])
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(release))
from score import load,validate,VIEWS,SPLITS
from score_coordinate_seeds import HISTORY
from bindings import SIM
from predict import modes
sys.path.insert(0,str(SIM))
from experiments.pamf_lora_main.data import TARGET

cases=[(r117,'SIR1'),(r128,'PDV4'),(r128,'PDV12')]+[(r152,'CNR'+str(i)) for i in range(64)]+[(r153,'MRL'+str(i)) for i in range(160)]
contrasts=[["A","base"],["B","base"],["C","base"],["D","base"],["E","base"],["F","base"],["G","base"],["H","base"],["I","base"],["J","base"],["K","base"],["L","base"],["M","base"],["N","base"],["O","base"],["P","base"],["Q","base"],["R","base"],["S","base"],["T","base"],["A","mI"],["B","mI"],["C","mI"],["D","mI"],["C","A"],["C","B"],["D","C"],["E","mE"],["F","mL"],["G","mA"],["H","mI"],["C","E"],["F","C"],["H","C"],["G","C"],["I","cB"],["J","cB"],["K","cB"],["M","cB"],["K","J"],["L","K"],["L","I"],["N","M"],["N","I"],["N","L"],["O","N"],["P","N"],["P","O"],["Q","cD"],["R","Q"],["S","R"],["T","S"],["T","R"]]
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
    labels='ABCDEFGHIJKLMNOPQRST'
    nclass=len(np.unique(truth))
    clean=raw[0,:,0].astype(np.int64)
    assert np.array_equal(np.unique(truth),np.arange(nclass))
    ng=nclass*nclass
    names=(*VIEWS,'six')
    prior=decisions(r128,'PDV4')
    def from_group(g,c):
        if c=='base':return prior
        if c.startswith('c'):return decisions(r152,'CNR'+str(8*g+labels.index(c[-1])))
        if c.startswith('m'):return decisions(r153,'MRL'+str(20*g+labels.index(c[-1])))
        return decisions(r154,'BMR'+str(20*g+labels.index(c)))
    mat=np.zeros((len(contrasts),8,8,ng,6),dtype=np.int64)
    for g in range(8):
        pred={c:from_group(g,c) for c in set(x for pair in contrasts for x in pair)}
        for j,(a,b) in enumerate(contrasts):
            prev,now=pred[b],pred[a]
            for scene,(p1,p2) in enumerate(zip(prev,now,strict=True)):
                changed=p1!=p2
                x,y=p1[changed],p2[changed]
                cls=truth[changed]
                ref=clean[changed]
                ix=x*nclass+y
                masks=(np.ones_like(x,dtype=bool),cls==y,cls==x,ref==y,ref==x,ref==cls)
                for k,mask in enumerate(masks):
                    mat[j,g,scene,:,k]=np.bincount(ix[mask],minlength=ng)
            mat[j,g,7]=mat[j,g,1:7].sum(0)
            assert int((now[1:]==truth).sum()-(prev[1:]==truth).sum())==int(mat[j,g,7,:,1].sum()-mat[j,g,7,:,2].sum())
    for j,(a,b) in enumerate(contrasts):
        for s,scene in enumerate(names):
            t=mat[j,:,s]
            u=t.sum(0)
            for ix,values in enumerate(u):
                old,new=divmod(ix,nclass)
                if old==new:continue
                num,fix,harm,gain,loss,clean_ok=map(int,values)
                net=t[:,ix,1]-t[:,ix,2]
                delta=t[:,ix,0]-t[:,new*nclass+old,0]
                rows.append(dict(side=side,a=a,b=b,scene=scene,old=old,new=new,
                                 switches=num,fix=fix,harm=harm,other=num-fix-harm,
                                 reference_gain=gain,reference_loss=loss,clean_ok=clean_ok,
                                 positive=int((net>0).sum()),negative=int((net<0).sum()),
                                 direction_positive=int((delta>0).sum()),direction_negative=int((delta<0).sum())))
print(json.dumps(rows))
