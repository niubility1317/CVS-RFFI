"""Standalone truth-side scorer. Validate the entire row before connecting any truth."""
import csv
import sys
import tempfile
import zipfile
from pathlib import Path
import numpy as np
from bindings import CLASSES, SPLITS, VIEWS, SIM, WFULL, ROOT, read, save, wisig_config
from predict import modes
from panel import PANEL, SCREEN_ARMS, positions


def validate(folder,side,arm,groups):
    expected=modes(arm)
    meta=read(folder/"complete.json")
    if (meta["truth_read"] is not False or meta["side"]!=side or meta["arm"]!=arm or
            meta["modes"]!=expected or meta["views"]!=list(VIEWS)):
        raise ValueError("Row not frozen")
    screen = arm in SCREEN_ARMS
    if meta.get("panel") != (PANEL if screen else None):
        raise ValueError("Wrong scoring population")
    arrays=[]
    ids={}
    with np.load(folder/"predictions.npz",allow_pickle=False) as data:
        for ordinal,(group,count) in enumerate(groups.items()):
            if screen:
                expected_rows=positions(side,ordinal,count)
                count=len(expected_rows)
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
            if side=="wisig" or screen:
                ids[group]=data[group+"__ids"]
                if side=="lora" and not np.array_equal(ids[group],expected_rows):
                    raise ValueError("LoRa panel order mismatch")
    return np.concatenate(arrays,axis=1),ids


def load(folder,side,arm,archive):
    if side=="lora":
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
        from experiments.pamf_lora_main.data import TARGET, recording, label_ids, packet_indices
        groups=dict.fromkeys(TARGET,2000)
        pred,ids=validate(folder,side,arm,groups)
        labels=[]
        with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory() as temp:
            for j,rx in enumerate(TARGET):
                with recording(z,rx+"_test.h5",Path(temp)) as f:
                    order=packet_indices(2000,j)
                    if arm in SCREEN_ARMS:
                        order=order[ids[rx]]
                    labels.append(label_ids(f,2000)[order])
        return pred,np.concatenate(labels),{"rx":np.repeat(TARGET,400 if arm in SCREEN_ARMS else 2000)}
    sys.path[:0]=[str(SIM),str(SIM/"code")]
    from experiments.cric_dura_comparison.evaluation import handle
    pred,ids=validate(folder,side,arm,SPLITS)
    cfg=wisig_config("score")
    for ordinal,group in enumerate(SPLITS):
        source = cfg["tests"][group]["views_root"] if arm.startswith("BAG42-s") and folder.parents[1].name == "20261222-phase1-pagr-paper-residual-wisig-m3-r01" else WFULL/group
        expected_ids=np.asarray(handle(source,cfg["classes"])[1])
        if arm in SCREEN_ARMS:
            expected_ids=expected_ids[positions(side,ordinal,len(expected_ids))]
        if not np.array_equal(ids[group],expected_ids):
            raise ValueError("Mismatched Main score IDs")
    rows=[]
    for group in SPLITS:
        mapping=read(Path(cfg["tests"][group]["truth"]))
        rows.extend(mapping[str(k)] for k in ids[group])
    strata={"split":np.repeat(list(SPLITS),[len(ids[g]) for g in SPLITS]),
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
                if view=="six" and axis!="tx" and arm.startswith("BAG42-s"):
                    for mode in names:
                        sub[mode]["macro_f1"]=float(np.mean([
                            details[v][axis][str(key)][mode]["macro_f1"] for v in VIEWS[1:]]))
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
