"""Export single-packet IQ-to-IQ models only, with same-side input/output validation."""
import csv
from pathlib import Path
import sys
import time
import shutil
import numpy as np
import torch

import bindings as b
from export_long import held, read_net, read_continuation
from fit import load, policy
from many import RUN as LORA_PARENT, LONG_STEPS
from noise_action_run import LocalN5
from action_run import WISIG_PARENT, STEPS, SEED
from unified_g_run import UnifiedG, ARMS
from panel import FROZEN_GUIDE_ARMS, LOCKED_FACTORIAL_ARMS, JOINT_RESIDUAL_ARMS, CYCLE_POSTERIOR_ARMS, WAVE_CONSISTENCY_ARMS, COHERENT_MODES_ARMS, CONSENSUS_ARMS, PACKET_METRIC_ARMS, RISK_FIELD_ARMS, BAND_SPACE_ARMS, ACTION_SURFACE_ARMS, SUPPORTED_REPAIR_ARMS, REPEATED_BENEFIT_ARMS, TEMPORAL_CRITIC_ARMS, TWIN_RESIDUAL_ARMS, CANDIDATE_BENEFIT_ARMS, PAIR_RANK_ARMS, FINGERPRINT_ARMS, PATH_REPLAY_ARMS, LOCAL_STEP_ARMS, STEP_REPLAY_ARMS, COORDINATE_ARMS, COORDINATE_REPEATS, PERIOD_DETAIL_ARMS


def native_model(side,key,root):
    from panel import MOTION_ARMS,MOTION_TWIN_ARMS,IMPACT_ARMS,IMPACT_REPEATS,SAMPLE_FIELD_ARMS,SAMPLE_FIELD_REPEATS,REENTRY_ARMS,RESPONSE_ARMS
    if key in MOTION_ARMS+MOTION_TWIN_ARMS+IMPACT_ARMS+IMPACT_REPEATS+SAMPLE_FIELD_ARMS+SAMPLE_FIELD_REPEATS+REENTRY_ARMS+RESPONSE_ARMS:
        if key in RESPONSE_ARMS:
            from noise_response_run import metadata, Recovery
        elif key in REENTRY_ARMS:
            from noise_reentry_run import metadata, Recovery
        elif key in SAMPLE_FIELD_REPEATS:
            from sample_replicas_run import metadata, Recovery
        elif key in SAMPLE_FIELD_ARMS:
            from sample_field_run import metadata, Recovery
        elif key in IMPACT_REPEATS:
            from branch_replicas_run import metadata, Recovery
        elif key in IMPACT_ARMS:
            from branch_impact_run import metadata, Recovery
        elif key in MOTION_TWIN_ARMS:
            from motion_twins_run import metadata, Recovery
        else:
            from motion_field_run import metadata, Recovery
        folder=root/side/key
        actual=b.read(folder/"frozen.json")
        if any(actual.get(k)!=v for k,v in metadata(side,key).items()):
            raise ValueError("Wrong restoration parent or policy")
        rule=key[:-1] if key in IMPACT_REPEATS+SAMPLE_FIELD_REPEATS else key
        return load(folder/"final.pt",Recovery(rule,b.N[side])).eval().requires_grad_(False)
    if key in PERIOD_DETAIL_ARMS:
        from period_detail_run import metadata, DetailInverse
        folder=root/side/key
        actual=b.read(folder/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in metadata(side,key).items()):
            raise ValueError("Wrong detail components")
        return load(folder/"final.pt",DetailInverse(key,b.N[side])).eval().requires_grad_(False)
    if key in COORDINATE_REPEATS:
        from coordinate_seeds_run import metadata, Recovery
        folder=root/side/key
        actual=b.read(folder/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in metadata(side,key).items()):
            raise ValueError("Wrong coordinate replicate")
        return load(folder/"final.pt",Recovery(key[:-1],b.N[side])).eval().requires_grad_(False)
    if key in COORDINATE_ARMS:
        from coordinate_fusion_run import metadata, Recovery
        folder=root/side/key
        actual=b.read(folder/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in metadata(side,key).items()):
            raise ValueError("Wrong composition or side")
        return load(folder/"final.pt",Recovery(key,b.N[side])).eval().requires_grad_(False)
    if key in STEP_REPLAY_ARMS:
        from step_replay_run import metadata,rule
        from local_step import Recovery
        folder=root/side/key
        actual=b.read(folder/"frozen.json")
        if any(k not in actual or actual.get(k)!=v for k,v in metadata(side,key).items()):
            raise ValueError("Wrong replay or dataset")
        return load(folder/"final.pt",Recovery(rule(key),b.N[side])).eval().requires_grad_(False)
    if key in LOCAL_STEP_ARMS:
        from local_step_run import metadata, Recovery
        folder=root/side/key
        actual=b.read(folder/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in metadata(side,key).items()):
            raise ValueError("Wrong local step policy or side")
        return load(folder/"final.pt",Recovery(key,b.N[side])).eval().requires_grad_(False)
    if key in PATH_REPLAY_ARMS:
        from path_replay_run import metadata, Recovery
        folder=root/side/key
        actual=b.read(folder/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in metadata(side,key).items()):
            raise ValueError("Wrong path and replay binding")
        return load(folder/"final.pt",Recovery(key,b.N[side])).eval().requires_grad_(False)
    if key in FINGERPRINT_ARMS:
        from fingerprint_preserve_run import metadata, Recovery
        folder=root/side/key
        actual=b.read(folder/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in metadata(side,key).items()):
            raise ValueError("Wrong fingerprint training identity")
        return load(folder/"final.pt",Recovery(b.N[side])).eval().requires_grad_(False)
    if key in PAIR_RANK_ARMS:
        from pair_rank_run import metadata, Recovery
        folder=root/side/key
        actual=b.read(folder/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in metadata(side,key).items()):
            raise ValueError("Wrong ranked candidate model")
        return load(folder/"final.pt",Recovery(key,b.N[side])).eval().requires_grad_(False)
    if key in CANDIDATE_BENEFIT_ARMS:
        from candidate_benefit_run import metadata, Recovery
        folder=root/side/key
        actual=b.read(folder/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in metadata(side,key).items()):
            raise ValueError("Wrong candidate bank")
        return load(folder/"final.pt",Recovery(key,b.N[side])).eval().requires_grad_(False)
    if key in TWIN_RESIDUAL_ARMS:
        from twin_residual_run import metadata, TwinInverse
        folder=root/side/key
        actual=b.read(folder/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in metadata(side,key).items()):
            raise ValueError("Wrong paired inverse")
        return load(folder/"final.pt",TwinInverse(key,b.N[side])).eval().requires_grad_(False)
    if key in TEMPORAL_CRITIC_ARMS:
        from temporal_critic_run import metadata, CriticInverse
        folder=root/side/key
        actual=b.read(folder/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in metadata(side,key).items()):
            raise ValueError("Wrong temporal critic")
        return load(folder/"final.pt",CriticInverse(key,b.N[side])).eval().requires_grad_(False)
    if key in REPEATED_BENEFIT_ARMS:
        from repeated_benefit_run import metadata, RepeatedInverse
        folder=root/side/key
        actual=b.read(folder/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in metadata(side,key).items()):
            raise ValueError("Wrong repeated benefit model")
        return load(folder/"final.pt",RepeatedInverse(key,b.N[side])).eval().requires_grad_(False)
    if key in SUPPORTED_REPAIR_ARMS:
        from supported_repair_run import metadata, ValueInverse
        folder=root/side/key
        actual=b.read(folder/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in metadata(side,key).items()):
            raise ValueError("Wrong benefit model")
        return load(folder/"final.pt",ValueInverse(key,b.N[side])).eval().requires_grad_(False)
    if key in ACTION_SURFACE_ARMS:
        from action_surface_run import metadata, SurfaceInverse
        folder=root/side/key
        actual=b.read(folder/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in metadata(side,key).items()):
            raise ValueError("Wrong response surface")
        return load(folder/"final.pt",SurfaceInverse(key,b.N[side])).eval().requires_grad_(False)
    if key in BAND_SPACE_ARMS:
        from band_space_run import metadata, BandInverse
        folder=root/side/key
        actual=b.read(folder/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in metadata(side,key).items()):
            raise ValueError("Wrong detail components")
        return load(folder/"final.pt",BandInverse(key,b.N[side])).eval().requires_grad_(False)
    if key in RISK_FIELD_ARMS:
        from risk_field_run import metadata, RiskField
        folder=root/side/key
        actual=b.read(folder/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in metadata(side,key).items()):
            raise ValueError("Wrong risk components")
        return load(folder/"final.pt",RiskField(key,b.N[side])).eval().requires_grad_(False)
    if key in PACKET_METRIC_ARMS:
        from packet_metric_run import contract as expected_pm, MetricInverse
        folder=root/side/key
        actual=b.read(folder/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in expected_pm(side,key).items()):
            raise ValueError("Wrong metric components")
        return load(folder/"final.pt",MetricInverse(key,b.N[side])).eval().requires_grad_(False)
    if key in CONSENSUS_ARMS:
        from coherent_consensus_run import meta as expected, Consensus
        folder=root/side/key
        actual=b.read(folder/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in expected(side,key).items()):
            raise ValueError("Wrong consensus components")
        return load(folder/"final.pt",Consensus(key,b.N[side])).eval().requires_grad_(False)
    if key in CYCLE_POSTERIOR_ARMS+WAVE_CONSISTENCY_ARMS+COHERENT_MODES_ARMS:
        if key in COHERENT_MODES_ARMS:
            from coherent_modes_run import CoherentModes as Model, contract
        elif key in WAVE_CONSISTENCY_ARMS:
            from wave_consistency_run import WaveConsistency as Model, contract
        else:
            from cycle_posterior_run import CyclePosterior as Model, contract
        if side not in b.SIDES:
            raise ValueError("Unknown source")
        folder=root/side/key
        meta=b.read(folder/"frozen.json")
        src=b.RUNS/b.RX_RUN/side if side=="wisig" else b.LEGACY_PARENT/side
        if any(k not in meta or meta[k]!=v for k,v in contract(side,key,src).items()):
            raise ValueError("Wrong cycle posterior contract")
        return load(folder/"final.pt",Model(key,b.N[side])).eval().requires_grad_(False)
    if key=="N5":
        return read_net(root,side,"Z0" if side=="wisig" else "N5")
    if key=="O7":
        return read_continuation(root,side,key)
    if key!="NA13" and key not in ARMS+FROZEN_GUIDE_ARMS+LOCKED_FACTORIAL_ARMS+JOINT_RESIDUAL_ARMS:
        raise ValueError("Not a unified IQ model")
    folder=root/side/key
    m=b.read(folder/"frozen.json")
    source=b.RUNS/b.RX_RUN/side if side=="wisig" else b.LEGACY_PARENT/side
    parent=b.RUNS/WISIG_PARENT/side/"Z0" if side=="wisig" else b.RUNS/LORA_PARENT/side/"N5"
    keys=("side","stage","source","parent","seed","steps","base_steps","reader_seed",
          "teacher","target_reads","U_label_reads","student_to_g","g_updated","f_updated")
    if tuple(m[k] for k in keys)!=(side,key,source.as_posix(),parent.as_posix(),SEED,STEPS[side],
            6000+LONG_STEPS[side],2026092701 if side=="wisig" else 2026092702,
            True,0,0,False,True,key=="NA13"):
        raise ValueError("Wrong side, parent or training contract")
    # FG changes the source-only objective, not the deployed UG12/UG13 network.
    architecture=("UG13" if FROZEN_GUIDE_ARMS.index(key)%2 else "UG12") if key in FROZEN_GUIDE_ARMS else key
    if key in LOCKED_FACTORIAL_ARMS:
        architecture="UG16"
    if key in JOINT_RESIDUAL_ARMS:
        from joint_residual_run import CoupledG
        net=CoupledG(key)
    else:
        net=LocalN5(key) if key=="NA13" else UnifiedG(architecture)
    return load(folder/"final.pt",net).eval().requires_grad_(False)


def export(root,baseline,dest,keys,results):
    models=dest/"models"
    models.mkdir(exist_ok=True,parents=True)
    src=Path(__file__).with_name("restore_long.py")
    if not (dest/"restore.py").exists():
        shutil.copyfile(src,dest/"restore.py")
    print(torch.__version__,torch.cuda.get_device_name(),torch.get_num_threads(),flush=True)
    with results.open("x",encoding="utf8",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(["side","stage","device","packets","max_abs","relative_rms","p50_ms","p90_ms","bytes"])
        for side in b.SIDES:
            y,_=held(baseline,side)
            sample=y.view(6,50,-1)[:,:3].reshape(-1,b.N[side])
            for key in keys:
                net=native_model(side,key,root)
                for device in ("cpu","cuda"):
                    file=models/f"{key}-{side}-{device}.pt"
                    if file.exists():
                        raise FileExistsError(file)
                    net=net.to(device)
                    example=sample[:1].to(device)
                    frozen=torch.jit.freeze(torch.jit.trace(net,example,check_trace=False))
                    tags=dict(side=side,length=str(b.N[side]),stage=key,backend=device)
                    frozen.save(str(file),_extra_files=tags)
                    loaded=torch.jit.load(str(file),map_location=device).eval()
                    errors=[]
                    delays=[]
                    with torch.inference_mode():
                        for v in sample.to(device).split(1):
                            ref=net(v)
                            actual=loaded(v)
                            torch.testing.assert_close(actual,ref,atol=2.e-5,rtol=1.e-4)
                            errors.append([float((actual-ref).abs().max()),
                                           float((actual-ref).norm()/ref.norm().clamp_min(1.e-9))])
                        for _ in range(6):
                            loaded(example)
                        for v in sample.to(device).split(1):
                            if device=="cuda":
                                torch.cuda.synchronize()
                            start=time.perf_counter()
                            loaded(v)
                            if device=="cuda":
                                torch.cuda.synchronize()
                            delays.append(1.e3*(time.perf_counter()-start))
                    row=[side,key,device,len(errors),*np.max(errors,axis=0),*np.percentile(delays,[50,90]),
                         file.stat().st_size]
                    w.writerow(row)
                    stream.flush()
                    print("VERIFIED",*row,flush=True)


if __name__=="__main__":
    policy()
    export(*map(Path,sys.argv[1:4]),sys.argv[5:],Path(sys.argv[4]))
