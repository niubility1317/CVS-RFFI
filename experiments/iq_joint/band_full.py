"""Frozen paper replication of a preregistered SBR primary and its unmodified parent."""
import os
import sys
import torch
import band_repair_run as dev
import pgt2_paper as reference
from band_repair_run import b, q, policy, dispatch

KEY = os.environ["SUBBAND_ARM"]
if KEY not in ("SBR7","SBR15","MGC7"):
    raise ValueError("Only preregistered primary outputs are eligible")
if KEY=="MGC7":
    import margin_gain_run as route
    PARENT = route.q.PARENT
else:
    route = dev
    PARENT = q.CONFIG[KEY][0]
RUN = f"20261224-phase1-{KEY.lower()}-full-wisig-lora-m4-r01"
ROOT = b.RUNS/RUN
SEEDS = reference.SEEDS
GROUP = "main"


def modes(group):
    if group!=GROUP:
        raise ValueError("Wrong paper group")
    return (KEY,PARENT)


def render(net,group,y,heads):
    if KEY=="MGC7":
        data = route.q.parts(net.backbone,y)
        z,result = data[0],net.correct(data)
    else:
        z = net.backbone(y)
        result = net.correct(z,q.features(y,z))
    diagnostics = torch.cat((q.rms(y),q.rms(z),q.rms(result),q.rms(result-z)),1)
    return {KEY:result,PARENT:z},diagnostics


@torch.no_grad()
def prepare(side):
    net = route.restore(side,KEY).cuda()
    original = dev.backbone(side,PARENT).cuda()
    sample = reference.source_sample(side)[:4]
    pair,_ = render(net,GROUP,sample,{})
    torch.testing.assert_close(pair[PARENT],original(sample))
    torch.testing.assert_close(pair[KEY],net(sample))
    seeds = []
    for seed,reader,encode in reference.paper.readers(side):
        reference.decide(reader,encode(pair[KEY]),side)
        seeds.append(seed)
    if tuple(seeds)!=SEEDS:
        raise ValueError("Mismatched reader seeds")
    b.save(ROOT/side/"source.json",dict(side=side,model=KEY,parent=PARENT,source=str(route.ROOT),
           seeds=seeds,target_reads=0,U_label_reads=0,status="PASS"))
    print("SOURCE_CHECKPOINT_PASS",side,KEY,PARENT,flush=True)


def tasks():
    jobs = []
    for side in ("lora","wisig"):
        for stage,dep,files in (
            ("prepare",[],["source.json"]),
            ("predict",[side+"-prepare-main"],["main/predictions.npz","main/complete.json"]),
            ("score",[side+"-predict-main"],["main/scored.json","main/summary.csv"])):
            jobs.append((side+"-"+stage+"-main",stage,[stage,side,GROUP],dep,
                         [ROOT/side/name for name in files]))
    return jobs


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),4,"band_full.py","band_full.py",set,dev.Capacity())
    else:
        stage,side,group = sys.argv[1:]
        if [stage,side,group] not in [job[2] for job in tasks()]:
            raise ValueError("Unknown full population job")
        policy()
        if stage=="score":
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
                (ROOT/side/group).mkdir()
                reference.old.paired_predict(side,group,ROOT,RUN,net,{},modes(group),render,
                                             reference.source_sample)
