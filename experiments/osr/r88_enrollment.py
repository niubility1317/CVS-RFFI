"""Run only the last frozen carrier of R88 on the next authorized enrollment batch."""
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np


def nominate(config,old,n,names,ids):
    if not old:
        return None
    # Isolate the published version of SCALR and its imports. Never load query files.
    args=[sys.executable,"-B","-m","experiments.osr.r88_enrollment",config,str(old),str(n)]
    proc=subprocess.run(args,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=""),
                        stdout=subprocess.PIPE,text=True)
    payload=json.loads(proc.stdout.strip().splitlines()[-1])
    if payload["ids"]!=list(ids) or payload["names"]!=list(names):
        raise ValueError("R88 enrollment order mismatch")
    p=np.asarray(payload["p"])
    if p.shape!=(5*(n-old),) or p.dtype.kind not in "iu" or (p<0).any() or (p>=old).any():
        raise ValueError("Invalid previous-gallery nominations")
    return p


def incoming(path,cfg,old,n):
    sizes=cfg["stages"]
    if old not in sizes[:-1] or n!=sizes[sizes.index(old)+1]:
        raise ValueError("Nonconsecutive registration")
    sid=cfg["splits"][sizes.index(n)]
    with np.load(path/f"local-{n-6}.npz",allow_pickle=False) as f:
        version=cfg["classifier_ref"]+"/S0Q0/"+sid
        names=f["names"].tolist()
        ids=f["ids"].tolist()
        if (f["path"].item()!="S0Q0" or str(f["version"])!=version or
                len(set(names))!=n or len(names)!=n or len(set(ids))!=5*n or len(ids)!=5*n):
            raise ValueError("Mismatched R88 support metadata")
        # Step.register concatenates the frozen per-record mapping before fitting new readout state.
        mapped={k[2:]:f[k][5*old:] for k in f.files if k.startswith("f_")}
    cap=path.parents[1]/cfg["aligned_run"]/"open_capsule"
    with np.load(cap/(sid+".npz"),allow_pickle=False) as f:
        if (str(f["capsule_id"])!=cfg["capsule"] or str(f["split_id"])!=sid or
                f["ids"].tolist()!=ids[5*old:] or f["names"].tolist()!=names[old:] or
                f["iq"].shape!=(5*(n-old),2,256) or "observed_iq" in mapped):
            raise ValueError("Wrong incoming support block")
        mapped["observed_iq"]=f["iq"]
    return names,ids,mapped


def replay(config,old,n):
    import experiments
    cfg=json.loads(Path(config).read_text(encoding="utf8"))
    if (cfg["r88_run"]!="20261227-phase2-scalr-neighbor-mix03-s2026092701-r88"
            or cfg["r88_commit"]!="7b9fa1594d96b9d6394f2f081669e4c3a7d52959"
            or cfg["classifier_ref"]!="20261229-phase2-osr-aligned-wisig-s2026092701-r126"
            or cfg["classifier"]!="R88" or cfg["input_path"]!="S0Q0"):
        raise ValueError("Wrong R88 handoff")
    base=Path.cwd().parents[1]
    release=base/"releases"/(cfg["r88_run"]+"-release")
    experiments.__path__=[str(release/"experiments"),*experiments.__path__]
    from experiments.pamf_phase2_practical import scalr_confirm as r88
    if not Path(r88.__file__).resolve().is_relative_to(release.resolve()):
        raise ValueError("Missing published R88")
    path=base/"runs"/cfg["classifier_ref"]/"practical"
    state=r88.Registration.load(path,readout="neighbor",n=old-6,
              policy_dir=path,correction_dir=path,wave_dir=path,budget_dir=path)
    names,ids,mapped=incoming(path,cfg,old,n)
    head=state.methods[-1]
    if (list(head.ids)!=ids[:5*old] or list(head.names)!=names[:old] or
            set(mapped)!=(set(head.features)|{"observed_iq"}) or
            not all(len(v)==len(ids)-5*old for v in mapped.values())):
        raise ValueError("Invalid previous enrollment prefix")
    logits=r88.band_scores(state,mapped)["neighbor"]
    p=r88._decisions(logits,names[:old])[0]
    return dict(ids=ids,names=names,p=p.tolist())


if __name__=="__main__":
    print(json.dumps(replay(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))))
