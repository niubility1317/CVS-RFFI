"""Independent post-freeze scorer. No prediction, model fitting or checkpoint selection."""
from pathlib import Path
import json
import sys
import tempfile
import zipfile
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
F_RUN="20261027-phase1-pamf-repl-shuffled-views-m16-r02"
F_ROW="main_split-repl-shuffled_time-3view-s2026092701.json"
WH="20261123-phase1-wisig-r69-paired-main-m6-r01"
DISTANCES=(2,8,14,20,26,32,38,44,50,56,62)
SCENES=("clean","practical_high","practical_mid","practical_low_suburban","practical_high_urban","practical_mid_urban","practical_low_urban")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def counts(values,truth,keys):
    hit={k:values[:,i]==truth for i,k in enumerate(keys) if k not in ("active","dose","reference_gain")}
    result={k:int(v.sum()) for k,v in hit.items()}
    result.update(n=len(truth),active=int(values[:,keys.index("active")].sum()),
                  gain_reference=int(values[:,keys.index("reference_gain")].sum()))
    for name,z in hit.items():
        if name=="v18":
            continue
        a=int((hit["v18"]&~z).sum())
        b=int((z&~hit["v18"]).sum())
        assert a-b==result["v18"]-result[name]
        result[name+"_fix"]=a
        result[name+"_harm"]=b
    return result


def score(root,source):
    meta=read(root/"complete.json")
    side=meta["side"]
    if side=="kri":
        sizes={f"d{d}":4096 for d in DISTANCES}
    elif side=="wisig":
        sizes=dict(cross_rx=126000,cross_both=42000)
    elif side=="lora":
        from experiments.pamf_lora_main.data import TARGET,recording,label_ids,packet_indices
        sizes=dict.fromkeys(TARGET,2000)
    else:
        raise ValueError("Unknown dataset")
    views=SCENES if side=="kri" else ("clean","20","10","5")
    keys=meta["keys"]
    if meta["truth_access"] or meta["files"]!=[k+"_"+v for k in sizes for v in views]:
        raise ValueError("Missing or misordered views")
    predictions={}
    for k,n in sizes.items():
        for v in views:
            a=np.load(root/(k+"_"+v+".npy"),allow_pickle=False)
            if a.shape!=(n,len(keys)) or not np.isin(a[:,keys.index("dose")],[0,30,60,120]).all():
                raise ValueError("Prediction rows incomplete")
            predictions[k,v]=a
    totals={v:{} for v in views}
    detail={}
    for i,(k,n) in enumerate(sizes.items()):
        if side=="wisig":
            cfg=read(source/"runs"/F_RUN/"configs"/("score__"+F_ROW))
            truth=read(Path(cfg["tests"][k]["truth"]))
            with np.load(source/"runs"/WH/"full_views"/k/"index.npz",allow_pickle=False) as f:
                labels=np.asarray([truth[str(j)]["label"] for j in f["ids"]])
        elif side=="kri":
            labels=np.load(source/(k+".npy"),allow_pickle=False)
        else:
            with zipfile.ZipFile(source) as z,tempfile.TemporaryDirectory() as tmp:
                with recording(z,k+"_test.h5",Path(tmp)) as f:
                    labels=label_ids(f,2000)[packet_indices(2000,i)]
        assert labels.shape==(n,)
        detail[k]={}
        for v in views:
            detail[k][v]=row=counts(predictions[k,v],labels,keys)
            for name,value in row.items():
                totals[v][name]=totals[v].get(name,0)+value
    result=dict(dataset=side,channel=meta["kind"],summary=totals,detail=detail)
    with (root/"metrics.json").open("x",encoding="utf8") as out:
        json.dump(result,out,indent=2)
    print("SCORED",side,meta["kind"],[(k,v["raw"],v["v18"],v["n"]) for k,v in totals.items()])


if __name__=="__main__":
    score(Path(sys.argv[1]),Path(sys.argv[2]))
