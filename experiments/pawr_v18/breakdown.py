"""Break down already scored fixed predictions by device, receiver, day and intervention."""
import json
from pathlib import Path
import sys
import tempfile
import zipfile
import numpy as np


def breakdown(root, source):
    result=json.loads((root/"metrics.json").read_text(encoding="utf8"))
    meta=json.loads((root/"complete.json").read_text(encoding="utf8"))
    side=result["dataset"]
    if (side,result["channel"])!=(meta["side"],meta["kind"]):
        raise ValueError("Score/prediction row mismatch")
    classes={"wisig":6,"lora":10,"kri":16}[side]
    keys=meta["keys"]
    methods=[k for k in keys if k not in ("dose","reference_gain","active")]
    labels,rx,day=[],[],[]
    subgroups=list(result["detail"])
    if side=="wisig":
        config=source/"runs/20261027-phase1-pamf-repl-shuffled-views-m16-r02/configs/score__main_split-repl-shuffled_time-3view-s2026092701.json"
        tests=json.loads(config.read_text())["tests"]
    elif side=="lora":
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
        from experiments.pamf_lora_main.data import recording,label_ids,packet_indices,TARGET
        assert subgroups==list(TARGET)
    for i,group in enumerate(subgroups):
        if side=="wisig":
            truth=json.loads(Path(tests[group]["truth"]).read_text())
            with np.load(source/"runs/20261123-phase1-wisig-r69-paired-main-m6-r01/full_views"/group/"index.npz") as f:
                rows=[truth[str(p)] for p in f["ids"]]
            labels.extend(int(r["label"]) for r in rows)
            rx.extend(str(r["receiver"]) for r in rows)
            day.extend(str(r["day"]) for r in rows)
        elif side=="lora":
            with zipfile.ZipFile(source) as z,tempfile.TemporaryDirectory() as tmp:
                with recording(z,group+"_test.h5",Path(tmp)) as h5:
                    labels.extend(label_ids(h5,2000)[packet_indices(2000,i)])
            rx.extend([group]*2000)
        else:
            labels.extend(np.load(source/(group+".npy"),allow_pickle=False))
    labels=np.asarray(labels)
    assert np.array_equal(np.unique(labels),np.arange(classes))
    summary={}
    for view,totals in result["summary"].items():
        p=np.concatenate([np.load(root/(g+"_"+view+".npy"),allow_pickle=False) for g in subgroups])
        field={k:p[:,i] for i,k in enumerate(keys)}
        correct={k:field[k]==labels for k in methods}
        assert all(int(v.sum())==totals[k] for k,v in correct.items())
        row=dict(macro_f1={},dose={},by_tx={},by_rx={},by_day={})
        for k in methods:
            pred=field[k]
            m=np.bincount(labels*classes+pred,minlength=classes**2).reshape(classes,classes)
            row["macro_f1"][k]=float(np.mean(2*m.diagonal()/(m.sum(1)+m.sum(0))))
        for k,values in [("by_tx",labels),("by_rx",rx),("by_day",day),("dose",field["dose"])]:
            values=np.asarray(values)
            for value in np.unique(values):
                mask=values==value
                row[k][str(value)]=dict(n=int(mask.sum()),**{a:int(z[mask].sum()) for a,z in correct.items()})
        active=field["active"].astype(bool)
        # Predictions were produced by distinct classifier calls. Count numerical
        # disagreements on identical IQ and isolate actual waveform interventions.
        row["bypass_disagreements"]=int(((field["raw"]!=field["v18"])&~active).sum())
        chosen=np.where(field["reference_gain"],field["gain"],field["dura"])
        row["reference_disagreements"]=int((field["reference"]!=chosen).sum())
        def paired(a,b,mask):
            return [int((a&~b&mask).sum()),int((b&~a&mask).sum())]
        row["active_gain_reference"]=int((active & field["reference_gain"].astype(bool)).sum())
        row["active_vs_raw"]=paired(correct["v18"],correct["raw"],active)
        row["bypass_vs_raw"]=paired(correct["v18"],correct["raw"],~active)
        row["canonical_correct"]=int(np.where(active,correct["v18"],correct["raw"]).sum())
        row["active_vs_reference"]=paired(correct["v18"],correct["reference"],active)
        row["bypass_vs_reference"]=paired(correct["v18"],correct["reference"],~active)
        row["endpoint_oracle"]=int((correct["dura"]|correct["gain"]).sum())
        row["dura_only_correct"]=int((correct["dura"]&~correct["gain"]).sum())
        row["gain_only_correct"]=int((correct["gain"]&~correct["dura"]).sum())
        summary[view]=row
    return summary


if __name__=="__main__":
    print(json.dumps(breakdown(Path(sys.argv[1]),Path(sys.argv[2])),separators=(",",":")))
