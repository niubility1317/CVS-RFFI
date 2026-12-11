"""Isolate the dose response of matched dual-stage and residual fusion actions."""

import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_stage_advantage as s


q = s.q
PARENT = s.PARENT
DOSES = (.0015,.003,.006)
JOINT = (2,6,10,14,18)
LABELS = tuple(q.NAMES[j] for j in JOINT)
ROWS = tuple(j+k for j in range(0,len(q.NAMES),4) for k in (0,1,2))
BRANCH_COUNT = len(ROWS)
RATE = .20


def same_support_doses(y,ref,menu,support):
    width = y.shape[-1]//support.shape[-1]
    norm = q.eq.power(y.unflatten(-1,(-1,width))).sqrt()
    denom = q.eq.power(y).sqrt().clamp_min(1e-7)
    doses = y.real.new_tensor(DOSES)
    delta = (menu[:,ROWS]-ref[:,None])[:,None]
    options = ref[:,None,None]+delta*(doses/q.DOSE)[None,:,None,None]
    written = q.eq.power((options-ref[:,None,None]).unflatten(-1,(-1,width))).sqrt()
    expected = doses[None,:,None,None]*norm[:,None,None]*support[:,None,None]
    error = (written-expected).abs()/denom[:,None,None,None]
    if not bool(options.isfinite().all()) or error.amax()>1e-6:
        raise ValueError("Dose audit requires identical actual support for all branch actions")
    return options


def score_panel(pane,threshold,clean_cut):
    h,support,adoption,clean = pane
    raw,ref,native,pawr = h[:,:4].T
    wave = h[:,4:].unflatten(1,(len(DOSES),len(JOINT),3))
    valid = support.any(1)
    every = torch.ones_like(valid)
    gate = adoption[:,1]
    fixed = valid&(gate>threshold)
    top = q.stage.ranked_write(valid,gate,RATE)
    compare = q.ratio.residual.fixed.robust.compare
    found = ~ref&valid
    joint = wave[...,2]
    singles = wave[...,:2].flatten(2).any(2)
    result = dict(rows=len(h),support=int(valid.sum()),native=int(native.sum()),pawr=int(pawr.sum()),ref=int(ref.sum()),
        possible_by_dose=(found[:,None]&wave.flatten(2).any(2)).sum(0).tolist(),
        possible_joint_by_dose=(found[:,None]&joint.any(2)).sum(0).tolist(),
        possible_joint_only=(found[:,None]&joint.any(2)&~singles).sum(0).tolist(),
        possible_any_dose=int((found&wave.flatten(1).any(1)).sum()),
        possible_only_small=int((found&wave[:,:-1].flatten(1).any(1)&~wave[:,-1].flatten(1).any(1)).sum()),
        rates={})
    for key,write in (("matched",top),("fixed",fixed)):
        use_raw = ~write&(clean>=clean_cut)
        anchor = torch.where(use_raw,raw,ref)
        detail = []
        for i,dose in enumerate(DOSES):
            options = {}
            for j,name in enumerate(LABELS):
                d,g,combined = wave[:,i,j].T
                out = torch.where(write,combined,anchor)
                options[name] = dict(vs_ref=compare(combined,ref,write),vs_native=compare(out,native,every),
                    vs_pawr=compare(out,pawr,every),vs_dura=compare(combined,d,write),vs_gain=compare(combined,g,write),
                    vs_full_dose=compare(combined,joint[:,-1,j],write))
            detail.append(dict(dose=dose,actions=options))
        result["rates"][key]=dict(writes=int(write.sum()),raw=int(use_raw.sum()),dose=detail)
    return result


@torch.no_grad()
def run(project,side,out,batch):
    start = time.perf_counter()
    paths,parent = q.prior.source_parent(project,side)
    reader = q.dual.identity.reader(project,side)
    q.study.smoke(paths,parent,reader,side)
    cutoff = q.cg.cross.previous.cutoff(project,side)
    state = (paths,parent,q.ratio.adoption.load_rank(project,side),q.ratio.residual.fixed.robust.frozen_raw(project,side),
             q.ratio.load_paths(project,side),q.m.frozen_gates(project,side),cutoff)
    old = torch.load(project/"runs"/PARENT/side/"stage-selector.pt",map_location="cpu",weights_only=True)
    if old["side"]!=side or tuple(old["names"])!=q.NAMES or old["dose"]!=q.DOSE:
        raise ValueError("Expected own-side calibration for dose audit")
    threshold = old["threshold"][q.RATES.index(RATE),q.ADOPT.index("clean_opportunity")]
    clean_cut = old["clean_cut"][0]
    fake = torch.randn(2,256 if side=="wisig" else 8192,device="cuda",dtype=torch.complex64)
    refs,menu,_,_,support,_,_ = q.observe(fake,*state)
    smoke = same_support_doses(fake,refs[:,1],menu,support)
    if smoke.shape!=(2,len(DOSES),BRANCH_COUNT,fake.shape[-1]) or not bool(threshold.isfinite()&clean_cut.isfinite()):
        raise ValueError("Invalid dose sweep no-query smoke")
    print("PAWR_STAGE_DOSE_AUDIT_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    _,_,_,bank,holds = s.roles(project,side)
    p,amp,dose,limit = q.compact.teacher(project,side)
    results = []
    for rows in holds:
        labels = torch.cat([reader(x.cuda()) for x in bank["clean"][rows.tolist()].split(batch)]).argmax(1)
        views = []
        for view,packets in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
            parts = []
            for i in range(0,len(rows),batch):
                y = packets[i:i+batch].cuda()
                refs,menu,_,_,valid,opp,clean = q.observe(y,*state)
                raw,ref,dura,gain = refs.unbind(1)
                fixed = q.compact.forward(p,amp,dose,limit,y)
                native = dura if side=="wisig" else gain
                base = torch.stack((raw,ref,native,fixed),1)
                all_waves = torch.cat((base,same_support_doses(y,ref,menu,valid).flatten(1,2)),1)
                h = q.study.classified(reader,all_waves,batch,q.dual.identity.CLASSES_PER_SIDE[side]).argmax(2)
                parts.append(tuple(v.cpu() for v in (h==labels[i:i+len(y),None],valid,opp,clean)))
            rec = score_panel(tuple(torch.cat(x) for x in zip(*parts,strict=True)),threshold,clean_cut)
            views.append(rec)
            print("PAWR_STAGE_DOSE_AUDIT_VIEW",side,view,len(rows),rec["possible_joint_by_dose"],flush=True)
        results.append(views)
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,hold=[len(h) for h in holds],doses=DOSES,
        actions=LABELS,panels=results,elapsed_seconds=time.perf_counter()-start,
        claim="Reuse 1693 WiSig and 1613 LoRa U hold roles. Same frozen 1681 adoption and raw protection."))
    print("PAWR_STAGE_DOSE_AUDIT_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("root",type=Path)
    parser.add_argument("--batch",type=int,default=12)
    a=parser.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch)
