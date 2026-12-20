"""After-scoring joint correctness table. Reuse only the completed rows, with no new inference."""
import sys,os,json
from pathlib import Path
import numpy as np

release,r98,r100,r107,r110,r111,r113,r114,r115,r117,r118,r120,r122,r123,r126,r127,r128,r130,r156=map(Path,sys.argv[1:20])
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(release))
from score import load,validate,VIEWS,SPLITS
from score_coordinate_seeds import HISTORY
from bindings import SIM
from predict import modes
sys.path.insert(0,str(SIM))
from experiments.pamf_lora_main.data import TARGET

cases=[(r117,'SIR1'),(r128,'PDV4'),(r128,'PDV12')]+[(r156,'DSR'+str(i)) for i in range(160)]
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
    origin=decisions(r128,"PDV4")
    y=raw[:,:,0]==truth[None]
    clean=raw[0,:,0]==truth

    rx=info['rx']
    assert len(rx)==len(truth)
    rxnames,position=np.unique(rx,return_inverse=True)
    classes,tx=np.unique(truth,return_inverse=True)
    dim=len(rxnames)*len(classes)
    index=position*len(classes)+tx
    def count(v):
        return np.bincount(index,weights=v,minlength=dim).astype(np.int64)
    initial=origin==truth[None]
    for j in range(160):
        key='DSR'+str(j)
        final=decisions(r156,key)
        corr=final==truth[None]
        for scene,sl in [('six',slice(1,None)),('clean',slice(0,1)),('practical_low_suburban',slice(3,4)),('practical_low_urban',slice(6,7))]:
            before,after=initial[sl],corr[sl]
            fixes=(~before&after).sum(0)
            harms=(before&~after).sum(0)
            net=fixes-harms
            counts=dict(packets=np.ones(n),prior=before.sum(0),restored=after.sum(0),
                        fix=fixes,harm=harms,net=net,clean_right_net=net*clean,
                        more_right=net>0,more_wrong=net<0,both=(fixes>0)&(harms>0),
                        large_win=net>=3,large_loss=net<=-3)
            values={k:count(v) for k,v in counts.items()}
            assert sum(values['net'])==int(corr[sl].sum()-initial[sl].sum())
            for i in range(dim):
                a,b0=divmod(i,len(classes))
                rows.append(dict(key=key,side=side,scene=scene,rx=str(rxnames[a]),tx=int(classes[b0]),
                                **{k:int(v[i]) for k,v in values.items()}))
print(json.dumps(rows))
