"""Local truth side. Read labels only after all 105 groups and four outputs are checked."""
from pathlib import Path
import json
import sys
import tempfile
import zipfile
import csv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.pamf_lora_main.data import TARGET, VIEWS, label_ids, packet_indices, recording

NAMES=["raw","spectral","coherent","joint"]


def validate(root):
    meta=json.loads((root/"complete.json").read_text(encoding="utf8"))
    expected=[f"{r}__{s}.npy" for r in TARGET for s in VIEWS]
    if meta!=dict(names=expected,arms=NAMES,truth_read=False,protocol="lora_full_packets_v1",reader=2026092702,epoch=112):
        raise ValueError("Missing frozen row or reader mismatch")
    values=[]
    for name in expected:
        block=np.load(root/"predictions"/name,allow_pickle=False)
        if block.shape!=(2000,8) or not np.isfinite(block).all():
            raise ValueError("Incomplete predictions")
        y=block[:,:4]
        if (y!=y.astype(int)).any() or y.min()<0 or y.max()>9 or np.any(block[:,4]!=0) or np.any(block[:,5:]<0):
            raise ValueError("Invalid predictions or waveform edit")
        values.append(block)
    return np.stack(values).reshape(len(TARGET),len(VIEWS),2000,8)


def summarize(y,lab):
    rows={}
    y=y.reshape(-1,8)
    lab=np.broadcast_to(lab,lab.shape).reshape(-1)
    if len(y)!=len(lab):
        raise ValueError("Order mismatch")
    raw=y[:,0]==lab
    for col,key in enumerate(NAMES):
        pred=y[:,col].astype(int)
        cm=np.bincount(10*lab+pred,minlength=100).reshape(10,10)
        hit=pred==lab
        d=hit.astype(float)-raw.astype(float)
        rows[key]=dict(n=len(hit),correct=int(hit.sum()),accuracy=float(hit.mean()*100),
            f1=float(np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1)))*100),
            fix=int((hit&~raw).sum()),harm=int((raw&~hit).sum()),delta=float(100*d.mean()),
            edit_median_pct=float(100*np.median(y[:,4+col])),applied=int((y[:,4+col]>1e-6).sum()),
            by_tx=cm.diagonal().tolist())
    return rows


def score(root,archive):
    x=validate(root)
    ys=[]
    with zipfile.ZipFile(archive) as z,tempfile.TemporaryDirectory() as temp:
        for j,rx in enumerate(TARGET):
            with recording(z,rx+"_test.h5",Path(temp)) as f:
                ys.append(label_ids(f,2000)[packet_indices(2000,j)])
    lab=np.stack(ys)
    y=np.broadcast_to(lab[:,None,:],x.shape[:3])
    groups=[(scene,slice(j,j+1)) for j,scene in enumerate(VIEWS)]+[("six",slice(1,None))]
    summary={}
    detail={}
    for scene,ix in groups:
        summary[scene]=summarize(x[:,ix],y[:,ix])
        detail[scene]={rx:summarize(x[j,ix],y[j,ix]) for j,rx in enumerate(TARGET)}
        for key,res in summary[scene].items():
            deltas=[r[key]["delta"] for r in detail[scene].values()]
            res["rx_win"]=sum(d>0 for d in deltas)
            res["rx_loss"]=sum(d<0 for d in deltas)
    with (root/"metrics.json").open("x",encoding="utf8") as f:
        json.dump(dict(summary=summary,detail=detail),f,indent=2)
    with (root/"results.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["scene","method","n","correct","accuracy_pct","macro_f1_pct","delta_pp","fixed","harmed","edited","median_delta_rms_pct","rx_improved","rx_decreased"])
        for scene,rows in summary.items():
            for k,r in rows.items():
                writer.writerow([scene,k,*[r[a] for a in ("n","correct","accuracy","f1","delta","fix","harm","applied","edit_median_pct","rx_win","rx_loss")]])
    print("SCORED",[(k,round(v["accuracy"],4),v["fix"],v["harm"]) for k,v in summary["six"].items()])


if __name__=="__main__":
    score(Path(sys.argv[1]),Path(sys.argv[2]))
