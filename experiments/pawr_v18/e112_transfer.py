"""Retrospective source-only localization of the reader interaction. No tuning or query input."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F


@torch.no_grad()
def diagnostic(base, include_new):
    sys.path.insert(0,str(base/"releases"/"20261214-phase1-lora-coherent-e112-s2026122491-r01-release"/"experiments/pawr_v18"))
    import e112_recovery as job
    ctx=job.bind(base)
    from experiments.pamf_lora_main import pamf18_sat
    from experiments.pamf_lora_main import pawr_refit as api
    full=job.full
    w=pamf18_sat.setup(ctx)
    reader=w.Reader("cpu",seed=job.READER)
    folder=base/"runs"/job.SAT/"F"/f"pamf-{job.READER}"
    meta=job.read(folder/"complete.json")
    pamf18_sat.validate(meta,job.READER,folder.name)
    assert meta["frozen"]["epoch"]==112
    reader.load_state_dict(torch.load(folder/"best.pt",map_location="cpu",weights_only=True))
    reader.eval().requires_grad_(False)
    with np.load(folder/"normalization.npz") as f:
        stats=f["median"],f["scale"]
    src=Path(ctx["source_root"])
    c=full.source_contract(src)
    job._wave,job._rx,_,_=full.source_role(src,c,"U_s")
    rng=np.random.default_rng(job.SEED)
    job._levels=np.empty(len(job._wave),dtype=np.int32)
    chosen=[]
    for rx in np.unique(job._rx):
        ids=rng.permutation(np.flatnonzero(job._rx==rx))
        job._levels[ids]=np.resize(np.arange(1,7),len(ids))
        chosen.extend(ids[-120:])
    job._wave,job._rx,job._levels=[z[chosen] for z in (job._wave,job._rx,job._levels)]
    assert np.array_equal(np.bincount(job._levels)[1:],[100]*6)
    y=job.simulate((0,len(chosen)))
    x=job._wave
    # Use the actual E104 representation and paired gain weights, without target handles.
    _,v=api.p.library(base)
    p=v.q.dual.identity.source_teacher
    rel=base/'releases'/(p.__globals__['LORA_GAIN']+'-release')
    v.q.dual.identity.activate_wisig_archive(rel)
    v.q.dual.identity.activate_wisig_archive(Path(job.read(rel/'runtime.json')['w24_release_root']))
    from experiments.pamf_lora_main import w24_joint_pamf as joint
    from experiments.pamf_lora_main import w24_native_training as native_train
    rt=job.read(base/'runs'/p.__globals__['LORA_GAIN']/'frequency_inphase_native'/'fit-inputs.json')
    joint.activate(rt)
    sys.modules.pop("experiments.pamf_lora_main.physical",None)
    old=joint.load_classifier(rt,c,'cpu')
    from types import ModuleType
    pkg=ModuleType('lora_wide_dura_archive')
    archive=Path(rt['training_release_root'])
    pkg.__path__=[str(archive/'experiments/pamf_lora_main')]
    sys.modules[pkg.__name__]=pkg
    import experiments
    experiments.__path__.insert(0,str(archive/'experiments'))
    branch=native_train.task_model(None,"cpu")
    branch.core.innovation=native_train.spectral_innovation('frequency_inphase_native','cpu')
    native_train.load_stage(base/'runs'/api.cross.HISTORY,'frequency_inphase_native',c,branch.core,'cpu')
    branch.eval().requires_grad_(False)
    if include_new:
        new=job.ChirpRecovery()
        new.load_state_dict(torch.load(base/'runs'/'20261214-phase1-lora-coherent-e112-s2026122491-r01'/'lora/final.pt',map_location='cpu',weights_only=True))
        new.eval()
    def as_complex(q):
        return torch.view_as_complex(w.tensor(q.copy().view(np.float32),"cpu").view(-1,8192,2))
    def process(q):
        a=w.dsp.aperture(q)
        a0=joint.received_aperture(q,'cpu')
        assert torch.equal(a0,w.tensor(a,'cpu'))
        u=w.tensor(w.dsp.normalize(w.dsp.encode(a,'full'),stats),'cpu')
        assert u.shape[1:]==(6,2,256) and a0.shape[1:]==(8,2,432)
        lo,ho=old(a0)
        h=reader.encoder.features(u.flatten(0,1)).view(len(q),6,160)
        return lo,ho,u,h
    rows={}
    for start in range(0,len(x),24):
        yc=as_complex(y[start:start+24])
        signals=[x[start:start+24],y[start:start+24],np.from_dlpack(v.q.dual.lora_gain(branch,yc)[1].contiguous())]
        if include_new:
            signals.append(np.from_dlpack(new(yc)[2].contiguous()))
        reps=[process(q) for q in signals]
        label=lambda h:reader.encoder.classify_features(h.mean(1)).argmax(1)
        labels=label(reps[0][3])
        for key,(lo,ho,u,h) in zip(["raw","historical","new"],reps[1:]):
            distance=(u-reps[0][2]).square().mean((2,3)).view(len(u),3,2).mean(2)
            row=dict(e104=int((lo.argmax(1)==reps[0][0].argmax(1)).sum()),e112=int((label(h)==labels).sum()),
                     old_cos=float(F.cosine_similarity(ho,reps[0][1]).sum()),
                     new_cos=float(F.cosine_similarity(h.mean(1),reps[0][3].mean(1)).sum()))
            for i,k in enumerate(("first","steady","difference")):
                partial=reps[1][3].clone()
                partial[:,2*i:2*i+2]=h[:,2*i:2*i+2]
                row[k+"_only"]=int((label(partial)==labels).sum())
                row[k+"_mse"]=float(distance[:,i].sum())
            total=rows.setdefault(key,{})
            for k,z in row.items():
                total[k]=total.get(k,0)+z
    return dict(n=len(chosen),rows=rows)


if __name__=="__main__":
    torch.set_num_threads(3)
    print(json.dumps(diagnostic(Path(sys.argv[1]),len(sys.argv)>2)))
