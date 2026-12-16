"""Offline received-only, exact and shuffled field interventions on held source only."""
import csv
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
from action_run import SEED,STEPS,WISIG_PARENT
from export_long import held
from fit import load,policy
from iq_inverse import power
from many import RUN as LORA_PARENT
from physical_rank_run import config,physical_targets,PhysicalN5,ARMS
from centered_run import CalibratedN5, ARMS as CENTERED_ARMS
from noise_action_run import LocalN5, ARMS as NOISE_ARMS


FIELDS=("log_signal","log_noise","agc","blocked","echo_fraction_root","delay","spread","image")
CHECKED=tuple(a for a in ARMS if config(a)[0] not in ("AF8","LR0"))


def model(root,side,key):
    src=b.RUNS/b.RX_RUN/side if side=="wisig" else b.LEGACY_PARENT/side
    parent=b.RUNS/WISIG_PARENT/side/"Z0" if side=="wisig" else b.RUNS/LORA_PARENT/side/"N5"
    f=b.read(root/side/key/"frozen.json")
    keys=("side","stage","source","parent","seed","steps","reader_seed","target_reads","U_label_reads")
    if tuple(f[t] for t in keys)!=(side,key,src.as_posix(),parent.as_posix(),SEED,STEPS[side],
                                   2026092701 if side=="wisig" else 2026092702,0,0):
        raise ValueError("Wrong low-rank checkpoint")
    if key in NOISE_ARMS:
        net=LocalN5(key)
    else:
        net=CalibratedN5(key) if key in CENTERED_ARMS else PhysicalN5(config(key)[0])
    return load(root/side/key/"final.pt",net).cuda().eval().requires_grad_(False)


@torch.inference_mode()
def probe(artifacts,reader_root,stats_root,refs,baseline,study,*,scale=False):
    sys.path.insert(0,str(stats_root/"Joint"))
    from identify import lora_features
    for side in b.SIDES:
        tags={"side":"","seed":""}
        reader=torch.jit.load(str(reader_root/(side+"-frozen.pt")),map_location="cpu",_extra_files=tags).eval()
        if (tags["side"].decode(),int(tags["seed"]))!=(side,2026092701 if side=="wisig" else 2026092702):
            raise ValueError("Incorrect same-domain reader")
        if side=="lora":
            with np.load(stats_root/"lora-stats.npz",allow_pickle=False) as f:
                stats=f["median"],f["scale"]
        y,trace=held(baseline,side)
        with np.load(refs/(side+"-ref.npz"),allow_pickle=False) as f:
            if str(f["side"])!=side:
                raise ValueError("Incorrect diagnostic side")
            clean=torch.from_numpy(f["x"])
            target=clean.repeat(6,1) if side=="wisig" else torch.from_numpy(f["s"])

        def score(z):
            features=(torch.from_numpy(lora_features(z.numpy(),*stats)) if side=="lora" else
                      torch.view_as_real(z).transpose(1,2).contiguous())
            with torch.jit.optimized_execution(False):
                return torch.cat([reader(v) for v in features.split(10)])

        teacher=score(clean).repeat(6,1)
        keys=CENTERED_ARMS if study=="centered" else CHECKED
        suffix="-intervention.csv"
        if scale:
            keys=("DC0","DC1") if study=="centered" else ("LR2","HR5")
            suffix="-timescale.csv"
        with (artifacts/(side+suffix)).open("x",encoding="utf8",newline="") as out:
            w=csv.writer(out)
            w.writerow(["side","arm","case","n","agreement","kl","mse","rms_vs_received_only_pct",
                        "vs_adapter_off_pct",*FIELDS])
            for key in keys:
                net=model(artifacts,side,key)
                truth=physical_targets(trace,net.path.fields)
                items=[]
                for batch in y.split(10):
                    z,_,_,(q,_)=net.compute(batch.cuda(),"",False)
                    items.append((z.cpu(),q.cpu()))
                original=torch.cat([item[0] for item in items])
                pred=torch.cat([item[1] for item in items])
                r2=1-(truth-pred).double().square().sum((0,1))/(truth.double()-truth.double().mean((0,1))).square().sum((0,1)).clamp_min(1e-10)
                # Same scenario and different source packet. Also intervene across
                # scenarios of the same physical packet.
                cases={"inferred":None,"disabled":None,"exact":truth,
                       "other_packet":pred.view(6,50,*pred.shape[1:]).roll(1,1).reshape_as(pred),
                       "other_scene":pred.view(6,50,*pred.shape[1:]).roll(3,0).reshape_as(pred)}
                if scale:
                    # Keep the estimated signal local. Smooth the other estimates
                    # independently within each individual received packet.
                    avg=pred.mean(dim=1,keepdim=True).expand_as(pred)
                    cases={
                        "noise_mean":torch.cat((pred[...,:1],avg[...,1:2],pred[...,2:]),dim=-1),
                        "agc_block_mean":torch.cat((pred[...,:2],avg[...,2:]),dim=-1),
                        "except_signal_mean":torch.cat((pred[...,:1],avg[...,1:]),dim=-1),
                    }
                disabled=torch.cat([net(batch.cuda(),omit="path").cpu() for batch in y.split(10)])
                change=power(disabled-original).mean()
                for name,values in cases.items():
                    if name=="inferred":
                        z=original
                    elif name=="disabled":
                        z=disabled
                    else:
                        z=torch.cat([net.compute(v.cuda(),"",False,lambda _:q.cuda())[0].cpu()
                                     for v,q in zip(y.split(10),values.split(10))])
                    scores=score(z)
                    kl=F.kl_div(scores.log_softmax(1),teacher.softmax(1),reduction="none").sum(1).mean()
                    delta=power(z-original).mean()
                    n=int((scores.argmax(1)==teacher.argmax(1)).sum())
                    w.writerow([side,key,name,len(z),n,float(kl),float(power(z-target).mean()),
                                float(100*(delta/power(original).mean()).sqrt()),
                                float(100*(delta/change.clamp_min(1e-12)).sqrt()),
                                *r2.tolist(),*([""]*(8-len(r2)))])
                out.flush()
                print(side,key,"complete",flush=True)


if __name__=="__main__":
    policy()
    study=sys.argv[1]
    if study not in ("centered","physical_rank"):
        raise ValueError("Select the recorded intervention matrix")
    if len(sys.argv)<7 or sys.argv[7:] not in ([],["--scale"]):
        raise ValueError("Expected five source paths plus optional --scale")
    probe(*map(Path,sys.argv[2:7]),study,scale=bool(sys.argv[7:]))
