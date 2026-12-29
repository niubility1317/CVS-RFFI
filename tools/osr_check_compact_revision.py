"""CPU-only functional check on four registered states and synthetic score vectors, no query files."""
import io
import json
from pathlib import Path
import numpy as np

from experiments.osr import compact_revision as small,delayed_group_verifier as full
from experiments.osr.component_agreement_verifier import BIRTH


def check(root,config):
    root=Path(root)
    rng=np.random.default_rng(24319)
    space=config["capsule"]+"|"+config["classifier_ref"]+"|"+config["r88_commit"]
    source=root/config["run_id"]/"osr"
    prior=root/config["endpoint_ref"]/"osr"
    for n,sid in zip(BIRTH,config["splits"],strict=True):
        with np.load(prior/f"state-{n}.npz",allow_pickle=False) as history:
            names,ids=tuple(history["names"]),tuple(history["ids"])
        path=source/f"state-{n}.npz"
        small_state=small.Snapshot.from_full(path,names,ids,space=space,split=sid)
        with np.load(path,allow_pickle=False) as f:
            old=f["bias"]
        errors=[]
        flips=0
        for size in BIRTH:
            if size>n:
                break
            for i in range(24):
                z=rng.normal(size=(size,6))
                if i==0:
                    z.fill(1.)
                name=names[size-1]
                margin=float(rng.normal())
                a=full.verify_one(margin,z,old,name=name,names=names[:size],registered_at=size)
                b=small_state.verify(margin,name,z[:,0],roster=names[:size],space=space)
                errors.append(abs(a["margin"]-b["margin"]))
                flips+=int(a["output"]!=b["output"])
        image=io.BytesIO()
        np.savez(image,version=small.VERSION,space=small_state.space,names=names,ids=ids,
                 calibration=np.array(small_state.totals+small_state.offsets,np.float64))
        assert max(errors)<1.e-10 and not flips
        yield dict(n=n,numeric_bytes=small_state.numeric_bytes,original_numeric_bytes=old.nbytes,
                   full_file_bytes=path.stat().st_size,compact_file_bytes=image.tell(),checks=len(errors),
                   max_difference=max(errors),flips=flips)


if __name__=="__main__":
    cfg=json.loads(Path("configs/osr_aligned_243.json").read_text("utf8"))
    print(json.dumps(list(check(Path.cwd().parents[1]/"runs",cfg)),allow_nan=False))
