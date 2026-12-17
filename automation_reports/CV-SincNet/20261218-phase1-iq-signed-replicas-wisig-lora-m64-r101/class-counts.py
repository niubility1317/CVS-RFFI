"""Aggregate per-class prediction counts. Uses frozen outputs and existing aggregate scores only."""
import sys, json
from pathlib import Path
import numpy as np

def read(root,side,name,k):
    root=Path(root)
    scores=root if side=="wisig" else root.with_name(root.name+"-scores")
    m=json.loads((scores/side/name/"metrics.json").read_text())
    assert m["arm"]==name and m["side"]==side
    counts={}
    with np.load(root/side/name/"predictions.npz",allow_pickle=False) as pred:
        for key in pred.files:
            view=key.split("__")[-1]
            if view=="ids":
                continue
            y=pred[key][:,1]
            assert np.array_equal(y,np.rint(y)) and y.min()>=0 and y.max()<k
            counts[view]=counts.get(view,0)+np.bincount(y.astype(int),minlength=k)
    counts["six"]=sum(x for v,x in counts.items() if v!="clean")
    data={}
    for v,y in counts.items():
        tx=m["details"][v]["tx"]
        n=np.asarray([tx[str(i)]["restored"]["n"] for i in range(k)])
        tp=np.asarray([tx[str(i)]["restored"]["correct"] for i in range(k)])
        a=m["summary"][v]["restored"]
        assert tp.sum()==a["correct"] and y.sum()==n.sum()==a["n"] and np.all(y>=tp)
        expected=np.mean([r[:,6].mean() for w,r in data.items() if w!="clean"]) if v=="six" else (200*tp/(n+y)).mean()
        assert abs(expected-a["macro_f1"])<1.e-7
        data[v]=np.stack([n,y,tp,y-tp,100*tp/y,100*tp/n,200*tp/(n+y)],axis=1)
    return data

r98,r99,r100,r101=sys.argv[1:5]
rows=[]
for side,k in [("wisig",6),("lora",10)]:
    for suffix in ("","B","C"):
        for name in ["AVP14"]+["SRK"+str(i) for i in range(16)]:
            root=(r99 if suffix else r98) if name=="AVP14" else (r101 if suffix else r100)
            for scene,matrix in read(root,side,name+suffix,k).items():
                for j,x in enumerate(matrix):
                    rows.append(dict(side=side,seed=suffix or "A",arm=name,scene=scene,tx=j,
                                     n=int(x[0]),pred=int(x[1]),correct=int(x[2]),false_pos=int(x[3]),
                                     precision=x[4],recall=x[5],f1=x[6]))
print(json.dumps(rows,allow_nan=False))
