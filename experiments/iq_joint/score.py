"""Standalone truth-side scorer. Validate the entire row before connecting any truth."""
import csv
import sys
import tempfile
import zipfile
from pathlib import Path
import numpy as np
from bindings import CLASSES, SPLITS, VIEWS, SIM, WFULL, ROOT, read, save, wisig_config
from predict import modes


def validate(folder,side,arm,groups):
    expected=modes(arm)
    meta=read(folder/"complete.json")
    if (meta["truth_read"] is not False or meta["side"]!=side or meta["arm"]!=arm or
            meta["modes"]!=expected or meta["views"]!=list(VIEWS)):
        raise ValueError("Row not frozen")
    arrays=[]
    ids={}
    with np.load(folder/"predictions.npz",allow_pickle=False) as data:
        for group,count in groups.items():
            block=[]
            for v in VIEWS:
                a=data[group+"__"+v]
                if a.shape!=(count,len(expected)+1) or not np.isfinite(a).all() or (a[:,-1]<0).any():
                    raise ValueError("Incomplete prediction panel")
                p=a[:,:-1]
                if (p!=p.astype(int)).any() or p.min()<0 or p.max()>=CLASSES[side]:
                    raise ValueError("Invalid prediction class")
                block.append(a)
            arrays.append(np.stack(block))
            if side=="wisig":
                ids[group]=data[group+"__ids"]
    return np.concatenate(arrays,axis=1),ids


def load(folder,side,arm,archive):
    if side=="lora":
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
        from experiments.pamf_lora_main.data import TARGET, recording, label_ids, packet_indices
        groups=dict.fromkeys(TARGET,2000)
        pred,_=validate(folder,side,arm,groups)
        labels=[]
        with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory() as temp:
            for j,rx in enumerate(TARGET):
                with recording(z,rx+"_test.h5",Path(temp)) as f:
                    labels.append(label_ids(f,2000)[packet_indices(2000,j)])
        return pred,np.concatenate(labels),{"rx":np.repeat(TARGET,2000)}
    sys.path[:0]=[str(SIM),str(SIM/"code")]
    from experiments.cric_dura_comparison.evaluation import handle
    pred,ids=validate(folder,side,arm,SPLITS)
    cfg=wisig_config("score")
    for group in SPLITS:
        if not np.array_equal(ids[group],handle(WFULL/group,cfg["classes"])[1]):
            raise ValueError("Mismatched Main score IDs")
    rows=[]
    for group in SPLITS:
        mapping=read(Path(cfg["tests"][group]["truth"]))
        rows.extend(mapping[str(k)] for k in ids[group])
    strata={"split":np.repeat(list(SPLITS),list(SPLITS.values())),
            "rx":np.asarray([str(x["receiver"]) for x in rows]),
            "day":np.asarray([str(x["day"]) for x in rows])}
    return pred,np.asarray([r["label"] for r in rows]),strata


def summarize(block,y,names,k):
    truth=np.broadcast_to(y,block.shape[:2]).flatten().astype(int)
    p=block.reshape(-1,block.shape[-1])
    raw=p[:,0]==truth
    output={}
    for i,name in enumerate(names):
        cls=p[:,i].astype(int)
        hit=cls==truth
        cm=np.bincount(k*truth+cls,minlength=k*k).reshape(k,k)
        denom=cm.sum(0)+cm.sum(1)
        f1=np.mean(2*cm.diagonal()/np.maximum(denom,1))*100
        fix=int((~raw & hit).sum())
        harm=int((raw & ~hit).sum())
        output[name]=dict(n=len(hit),correct=int(hit.sum()),acc=100*float(hit.mean()),macro_f1=float(f1),
            fix=fix,harm=harm,delta=100*(fix-harm)/len(hit))
    return output


def score(folder,side,arm,archive=None):
    block,labels,strata=load(folder,side,arm,archive)
    k=CLASSES[side]
    if len(labels)!=block.shape[1] or set(labels.tolist())!=set(range(k)):
        raise ValueError("Truth mapping or class coverage differs")
    strata["tx"]=labels
    names=modes(arm)
    result={}
    details={}
    for pos,view in enumerate((*VIEWS,"six")):
        b=block[pos:pos+1] if pos<len(VIEWS) else block[1:]
        res=summarize(b,labels,names,k)
        if view=="six":
            for mode in names:
                res[mode]["macro_f1"]=float(np.mean([result[v][mode]["macro_f1"] for v in VIEWS[1:]]))
        res["edit_rms_median_pct"]=100*float(np.median(b[:,:,-1]))
        if arm=="R9":
            res["interaction_pp"]=res["joint_restored"]["delta"]-res["joint_raw"]["delta"]-res["restored"]["delta"]
            res["vs_matched_direct_pp"]=res["joint_restored"]["acc"]-res["matched_direct"]["acc"]
        result[view]=res
        details[view]={}
        for axis,group in strata.items():
            details[view][axis]={}
            for key in np.unique(group):
                mask=group==key
                sub=summarize(b[:,mask],labels[mask],names,k)
                if axis=="tx":
                    for rec in sub.values():
                        del rec["macro_f1"]
                details[view][axis][str(key)]=sub
    with (folder/"results.csv").open("x",encoding="utf8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["scene","mode","n","correct","accuracy_pct","macro_f1_pct","fix","harm","delta_pp"])
        for v,row in result.items():
            for key in names:
                writer.writerow([v,key,*row[key].values()])
    save(folder/"metrics.json",dict(side=side,arm=arm,summary=result,details=details))
    print("SCORED",side,arm,result["six"],flush=True)


if __name__=="__main__":
    side,arm=sys.argv[1:3]
    if side=="wisig":
        score(ROOT/side/arm,side,arm)
    elif side=="lora":
        score(Path(sys.argv[3]),side,arm,sys.argv[4])
    else:
        raise ValueError(side)
