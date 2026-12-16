"""Compare standalone, single-packet decisions to the unexported N607 pipeline on held source only."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch


def check(root,bundle):
    sys.path.insert(0,str(bundle))
    from identify import Identifier,LABELS
    from restore import VERSIONS
    torch.set_num_threads(2)
    if set(VERSIONS)!={a+d for a in ("AF8","AF9") for d in "ABC"}:
        raise ValueError("Incomplete joint package")
    summary=[]
    for device in ("cpu","cuda"):
        for key in VERSIONS:
            api=Identifier(key,device)
            for side in ("wisig","lora"):
                with np.load(root/(side+"-reference.npz"),allow_pickle=False) as f:
                    y,ref,feat,scores=(f[k] for k in ("received",key+"_iq",key+"_features",key+"_logits"))
                if len(y)!=18:
                    raise ValueError("Expected three packets per scenario")
                for _ in range(3):
                    api(y[0])
                changes=[]
                for i,packet in enumerate(y):
                    tick=time.perf_counter()
                    result,z=api(packet)
                    dt=(time.perf_counter()-tick)*1000
                    predicted=np.asarray(result["logits"])
                    inputs=api.prepare(z)
                    if (result["transmitter"]!=LABELS[side][predicted.argmax()] or
                            result["side"]!=side or result["version"]!=key):
                        raise ValueError("Wrong model binding")
                    changes.append([dt,abs(z-ref[i]).max(),abs(inputs-feat[i]).max(),
                                    abs(predicted-scores[i]).max(),float(predicted.argmax()!=scores[i].argmax())])
                ar=np.asarray(changes)
                if not np.isfinite(ar).all():
                    raise ValueError("Non-finite comparison")
                data=dict(version=key,side=side,device=device,count=len(ar),median_ms=np.median(ar[:,0]),
                          p95_ms=np.percentile(ar[:,0],95),max_iq=ar[:,1].max(),max_feature=ar[:,2].max(),
                          max_logits=ar[:,3].max(),disagreements=int(ar[:,4].sum()))
                summary.append(data)
                print(json.dumps(data),flush=True)
    for invalid in (np.zeros(2,dtype=np.complex64),np.zeros(256,dtype=np.float32),
                    np.full(8192,np.nan,dtype=np.complex64),np.zeros((1,256),dtype=np.complex64)):
        try:
            api(invalid)
        except ValueError:
            continue
        raise ValueError("Expected invalid input rejection")
    return summary


if __name__=="__main__":
    root,bundle=map(Path,sys.argv[1:])
    data=check(root,bundle)
    with (root/"joint-checks.json").open("x",encoding="utf8") as f:
        json.dump(data,f,indent=2)
    print("COMPLETE",len(data),sum(r["disagreements"] for r in data),flush=True)
