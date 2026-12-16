"""Inference-only study. Validate each parent on its own side before any scoring."""
import sys
import torch
import bindings as b
from coherent_consensus import Consensus,ARMS,METHODS
from cycle_posterior_run import RUN as CYCLE_RUN
from wave_consistency_run import RUN as MEASURE_RUN
from observable_run import RUN as OBS_RUN
from export_unified_g import native_model
from measure_run import predict_native
from fit import export, policy
from predict import decide

RUN="20261217-phase1-iq-coherent-consensus-wisig-lora-m8-r63"


def parents(side,key):
    if side not in b.SIDES or key not in ARMS:
        raise ValueError("Wrong consensus input")
    entries=[(b.RUNS/OBS_RUN,"O7"),(b.RUNS/CYCLE_RUN,"CP3")]
    if key in ARMS[2:]:
        entries.append((b.RUNS/MEASURE_RUN,"WC3"))
    return entries


def meta(side,key):
    return dict(side=side,stage=key,steps=0,base_steps=0,seed=None,trainable=0,seconds=0.,
                teacher=False,method=METHODS[ARMS.index(key)],source=(b.RUNS/b.RX_RUN/side
                if side=="wisig" else b.LEGACY_PARENT/side).as_posix(),
                parent=[(root/side/name/"final.pt").as_posix() for root,name in parents(side,key)],
                reader_seed=2026092701 if side=="wisig" else 2026092702,
                target_reads=0,U_label_reads=0,labelled_identity_updates=False,g_updated=False,
                f_updated=False,student_to_g=False,feedback_steps=0,pseudo_accepted=0,pseudo_exposure=0)


def assemble(side,key):
    components=[native_model(side,a,root) for root,a in parents(side,key)]
    if len(components)==2:
        components.append(None)
    return Consensus(key,b.N[side],components).eval().requires_grad_(False).cuda()


@torch.no_grad()
def run(stage,side,key=None):
    if side not in b.SIDES or (stage!="smoke" and key not in ARMS):
        raise ValueError("Wrong consensus row")
    if stage=="smoke":
        ref,exact,_=b.get_reader(side)
        x=b.tensor(b.roles(side,"U_s")[0][b.held_ids(side)[:4]])
        for arm in ARMS:
            model=assemble(side,arm)
            z=model(x)
            if z.shape!=x.shape or not z.isfinite().all() or decide(ref,exact(z),side).shape!=(4,):
                raise ValueError("Source measurement failure")
            torch.testing.assert_close(z[:1],model(x[:1]),rtol=2.e-4,atol=5.e-5)
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
        return
    folder=b.RUNS/RUN/side/key
    if stage=="predict":
        net=assemble(side,key)
        export(folder/"final.pt",net)
        b.save(folder/"frozen.json",dict(meta(side,key),params=sum(p.numel() for p in net.parameters()),
               peak_MiB=torch.cuda.max_memory_allocated()//2**20))
        predict_native(side,key,folder,net)
    elif stage=="score" and side=="wisig":
        from score import score
        score(folder,side,key)
    else:
        raise ValueError("Inference only. LoRa scoring stays on workstation.")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
