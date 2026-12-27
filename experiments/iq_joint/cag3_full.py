"""Full three-reader evaluation of the fixed CAG3 policy, reusing historical controls."""
import sys
import numpy as np
import torch

import os
os.environ["REC_NOISE_STUDY"]="CAG"
import noise_extrapolation_run as route
import band_repair_run as dev
import pgt2_paper as reference
from band_repair_run import b, policy
from band_repair import rms
from lcf_prune_run import benchmark

KEY,PARENT,GROUP = "CAG3","BTL1","main"
RUN = "20261227-phase1-cag3-full-wisig-lora-m4-r01"
ROOT = b.RUNS/RUN
PRIOR = b.RUNS/"20261224-phase1-mgc7-full-wisig-lora-m4-r01"
SEEDS = reference.SEEDS
BATCH = dict(wisig=384,lora=48)


def modes(group):
    if group!=GROUP:
        raise ValueError("No ablation in this full cohort")
    return KEY,PARENT


def render(net,group,y,heads):
    if group!=GROUP or heads:
        raise ValueError("Unexpected full prediction")
    z,_,_,_,answers = route.q.measure(net,y,(KEY,))
    result = answers[KEY]
    diag = torch.cat((rms(y),rms(z),rms(result),rms(result-z)),1)
    return {KEY:result},diag


@torch.no_grad()
def prepare(side):
    net = route.restore(side,KEY).cuda()
    sample = reference.source_sample(side)
    original = dev.backbone(side,PARENT).cuda()
    torch.testing.assert_close(net.backbone(sample[:4]),original(sample[:4]))
    wave = render(net,GROUP,sample[:4],{})[0][KEY]
    torch.testing.assert_close(wave,net(sample[:4]))
    full = sample[torch.arange(BATCH[side],device=sample.device)%len(sample)]
    batch_wave = render(net,GROUP,full,{})[0][KEY]
    torch.testing.assert_close(wave,batch_wave[:4],atol=.001,rtol=.001)
    readers = list(reference.paper.readers(side))
    if tuple(k for k,_,_ in readers)!=SEEDS:
        raise ValueError("Missing original reader")
    for _,ref,exact in readers:
        reference.decide(ref,exact(batch_wave),side)
    seed,ref,exact = readers[0]
    stats = benchmark({KEY:net},sample,exact,ref,side)[KEY]
    stats.update(gpu=torch.cuda.get_device_name(),reader=seed,peak_MiB=torch.cuda.max_memory_allocated()//2**20)
    dest = ROOT/side/GROUP
    dest.mkdir()
    b.save(dest/"cost.json",stats)
    b.save(ROOT/side/"source.json",dict(side=side,model=KEY,parent=PARENT,source=str(route.ROOT),
           seeds=SEEDS,target_reads=0,U_label_reads=0,status="PASS",reserved_MiB=torch.cuda.max_memory_reserved()//2**20))
    print("SOURCE_CHECKPOINT_PASS",side,KEY,PARENT,flush=True)


def validate_meta(meta,side,views,outputs,run):
    if (meta["truth_read"] is not False or meta["side"]!=side or meta["run"]!=run
            or meta["group"]!=GROUP or tuple(meta["seeds"])!=SEEDS
            or tuple(meta["outputs"])!=outputs or tuple(meta["views"])!=views
            or meta["reference"]!=reference.BASELINES[side].name):
        raise ValueError("Unexpected population, reference, reader or view")


def pair(new,old,n,classes):
    if (new.shape!=(n,3,1) or old.shape!=(n,3,2) or new.dtype!=np.uint8 or old.dtype!=np.uint8
            or new.max()>=classes or old.max()>=classes):
        raise ValueError("Wrong prediction dimensions or class range")
    return np.concatenate((new,old[:,:,1:]),axis=2)


def merge(side):
    # This CPU stage has no truth input. All seven parts must exist first.
    if side=="lora":
        sys.path.extend([str(b.SIM),str(b.SIM/"code")])
        from experiments.pamf_lora_main.data import TARGET
        groups = dict.fromkeys(TARGET,2000)
    else:
        groups = b.SPLITS
    folder = ROOT/side/GROUP
    saved = PRIOR/side/GROUP
    validate_meta(b.read(saved/"complete.json"),side,b.VIEWS,("MGC7",PARENT),PRIOR.name)
    merged,times = {},{}
    with np.load(saved/"predictions.npz",allow_pickle=False) as history:
        for j,v in enumerate(b.VIEWS):
            part = ROOT/side/("part"+str(j))/side/GROUP
            meta = b.read(part/"complete.json")
            validate_meta(meta,side,(v,),(KEY,),RUN)
            times[v] = meta["seconds"]
            with np.load(part/"predictions.npz",allow_pickle=False) as trial:
                for group,n in groups.items():
                    key = group+"__"+v
                    if side=="wisig" and v=="clean":
                        index = group+"__ids"
                        if not np.array_equal(trial[index],history[index]):
                            raise ValueError("Changed paper packet order")
                        merged[index] = trial[index]
                    merged[key] = pair(trial[key],history[key],n,b.CLASSES[side])
                    diag = trial[key+"__shift"]
                    if diag.shape!=(n,4) or not np.isfinite(diag).all():
                        raise ValueError("Incomplete waveform diagnostics")
                    merged[key+"__shift"] = diag
    with (folder/"predictions.npz").open("xb") as fp:
        np.savez_compressed(fp,**merged)
    b.save(folder/"complete.json",dict(run=RUN,side=side,group=GROUP,views=b.VIEWS,outputs=modes(GROUP),
           seeds=SEEDS,reference=reference.BASELINES[side].name,truth_read=False,
           seconds=sum(times.values()),view_seconds=times,reused_parent=str(saved)))
    print("PREDICTIONS_FROZEN",side,KEY,PARENT,flush=True)


def tasks():
    jobs = []
    for side in ("lora","wisig"):
        start = side+"-prepare-main"
        jobs.append((start,"prepare",["prepare",side,GROUP],[],
                     [ROOT/side/"source.json",ROOT/side/GROUP/"cost.json"]))
        preds = []
        for j in range(len(b.VIEWS)):
            tag = "part"+str(j)
            preds.append(side+"-predict-"+tag)
            d = ROOT/side/tag/side/GROUP
            jobs.append((preds[-1],"predict",["predict",side,tag],[start],
                         [d/"predictions.npz",d/"complete.json"]))
        folder = ROOT/side/GROUP
        jobs.append((side+"-score-merge","score",["merge",side,GROUP],preds,
                     [folder/"predictions.npz",folder/"complete.json"]))
        jobs.append((side+"-score-main","score",["score",side,GROUP],[side+"-score-merge"],
                     [folder/"scored.json",folder/"summary.csv",folder/"paired.csv"]))
    return jobs


def required(stage,side):
    if stage=="predict":
        peak = b.read(ROOT/side/"source.json")["reserved_MiB"]
        return max(4000 if side=="lora" else 2800,int(1.3*peak)+1600)
    return 9800 if side=="lora" else 6100


if __name__=="__main__":
    if len(sys.argv)==1:
        from rec_dispatch import dispatch
        dispatch(ROOT,tasks(),4,"cag3_full.py",required)
    else:
        stage,side,tag = sys.argv[1:]
        if [stage,side,tag] not in [job[2] for job in tasks()]:
            raise ValueError("Unknown full population job")
        policy()
        if stage=="merge":
            merge(side)
        elif stage=="score":
            import band_full_score
            band_full_score.evaluate(sys.modules[__name__],side)
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if stage=="prepare":
                prepare(side)
            else:
                net = route.restore(side,KEY).cuda()
                d = ROOT/side/tag
                (d/side/GROUP).mkdir(parents=True)
                reference.old.paired_predict(side,GROUP,d,RUN,net,{},(KEY,),render,
                                             None,only_view=b.VIEWS[int(tag[4:])],batch=BATCH[side])
