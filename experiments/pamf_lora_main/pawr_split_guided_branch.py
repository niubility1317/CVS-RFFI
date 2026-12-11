"""Train branch-specific directions from frozen-teacher marginal corrections on source U."""

import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_branch_residual as residual
from .shared_practical_urban_run import source_teacher


cg,eq,study,prior,compact,dual=residual.cg,residual.eq,residual.study,residual.prior,residual.compact,residual.dual
REFERENCE_RUN="20261211-phase1-pawr-branch-residual-lora-wisig-s2026121613"
HYPOTHESIS="F-guided complementary corrections"
DOSE=residual.DOSE
METHODS=("legacy_rank","physical_dura","physical_gain","physical_joint","guided_dura","guided_gain",
         "guided_joint","guided_reliable_mix")
ALIAS=dict(zip(residual.READOUTS,METHODS,strict=True))


def previous(project,side):
    run=REFERENCE_RUN+("-r01" if side=="wisig" else "-r02")
    state=torch.load(project/"runs"/run/side/"branch-residual.pt",map_location="cpu",weights_only=True)
    if (state["side"]!=side or tuple(state["recipes"])!=residual.RECIPES
            or tuple(state["actions"])!=residual.READOUTS or state["dose"]!=DOSE):
        raise ValueError("Wrong same-side physical branch parent")
    heads=tuple(residual.Branch().cuda().eval().requires_grad_(False) for _ in range(2))
    for net,weights in zip(heads,state["branches"][1],strict=True):
        net.load_state_dict(weights,strict=True)
    return heads


def teacher_margin(reader,wave,target):
    logits=reader(wave)
    actual=logits.gather(1,target[:,None]).squeeze(1)
    competing=logits.scatter(1,target[:,None],-torch.inf).logsumexp(-1)
    return actual-competing


def frozen_reader(project,side,recognize):
    guided=source_teacher(dict(project=str(project)),side,differentiable=True)
    fake=torch.randn(2,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
    with torch.no_grad():
        exact=recognize(fake)
    probe=fake.detach().requires_grad_(True)
    score=guided(probe)
    torch.testing.assert_close(score.detach(),exact,atol=1e-5,rtol=1e-5)
    grad,=torch.autograd.grad(score[:,0].sum(),probe)
    if not bool(grad.isfinite().all()) or not bool(grad.abs().amax()>0):
        raise ValueError("The default frozen source reader did not return an input derivative")
    print("PAWR_GUIDED_BRANCH_FROZEN_READER_NO_QUERY_PASS",side,flush=True)
    return guided


def allowed_target(direction,physical,head_margin,branch):
    """Add identity evidence while preserving the direction supported by paired IQ."""
    pc=torch.view_as_complex(physical.contiguous())
    radial=direction.real*(.55 if branch==0 else 1.)
    tangent=direction.imag*(1. if branch==0 else .40)
    v=torch.complex(radial,tangent)
    length=eq.power(pc).sqrt()
    target_unit=eq.unit_direction(pc)
    backward=(v*target_unit.conj()).real.mean(-1).clamp_max(0.)
    v=v-backward[...,None]*target_unit
    weight=(1.+head_margin.abs()/2.).reciprocal()
    guided=pc+1.5*eq.unit_direction(v)*(weight[:,None]*(length+.015))[...,None]
    return torch.view_as_real(guided).clamp(-1.5,1.5)


def source_target(y,clean,paths,parent,physical,teacher,labels,scene):
    with torch.no_grad():
        ends,mids=paths(y)
        row=torch.arange(len(y),device=y.device)
        anchor=study.parent_index(y,ends,mids,parent)
        x,width,_=residual.branch_features(y,ends,mids)
        base=residual.projecting_targets(y,clean,ends,mids,anchor)
        if scene==0:
            return x,base.zero_()
        ref=ends[row,anchor].unflatten(-1,(-1,width))
        level=eq.power(y.unflatten(-1,(-1,width))).sqrt()
        phase=ref/ref.abs().clamp_min(1e-6)
        patch=[]
        for k,net in enumerate(physical):
            coeff,_=net(x[:,k])
            step=DOSE*eq.unit_direction(residual.to_wave(coeff,ref,width))*level[...,None]
            safe=(step.abs()<=eq.AMP_CAP*ref.abs()+1e-8).all(-1)
            patch.append((ref+step*safe[...,None]).flatten(1))
    targets=[]
    for branch in (0,1):
        # Query the marginal gradient after the other branch's bounded edit.
        probe=patch[1-branch].detach().requires_grad_(True)
        margin=teacher_margin(teacher,probe,labels)
        gradient,=torch.autograd.grad(margin.sum(),probe)
        direction=residual.bins(gradient.detach().unflatten(-1,(-1,width))*phase.conj())
        targets.append(allowed_target(direction,base[:,1,branch],margin.detach(),branch))
    target=torch.stack((base[:,1],torch.stack(targets,1)),1)
    if not bool(target.isfinite().all()):
        raise ValueError("Nonfinite allowed source-only teacher target")
    return x,target


def cache(project,side,paths,parent,physical,teacher,bank,rows,batch):
    clean=bank["clean"][rows.tolist()]
    with torch.no_grad():
        labels=torch.cat([teacher(v.cuda()) for v in clean.split(batch)]).argmax(1)
    pieces=[]
    for scene,packets in enumerate(prior.prev.source_views(project,side,bank,rows)):
        for j in range(0,len(packets),batch):
            y=packets[j:j+batch].cuda()
            x,t=source_target(y,clean[j:j+len(y)].cuda(),paths,parent,physical,teacher,labels[j:j+len(y)],scene)
            pieces.append((x.cpu().half(),t.cpu().half(),torch.full((len(y),),scene==0,dtype=torch.bool)))
        print("PAWR_GUIDED_BRANCH_TARGETS",side,scene,len(rows),flush=True)
    return tuple(torch.cat(z) for z in zip(*pieces,strict=True))


def rename(panels):
    for p in panels:
        p["oracle_plus_physical"]=p.pop("oracle_plus_shared")
        p["guided_unique"]=p.pop("complementary_unique")
        p["joint_exclusive"]={ALIAS[name]:count for name,count in p["joint_exclusive"].items()}
        for rate in p["rates"].values():
            for variant in rate.values():
                variant["modes"]={ALIAS[name]:row for name,row in variant["modes"].items()}
    return panels


def run(project,side,out,batch):
    start=time.perf_counter()
    paths,parent=prior.source_parent(project,side)
    recognize=dual.identity.reader(project,side)
    study.smoke(paths,parent,recognize,side)
    teacher=frozen_reader(project,side,recognize)
    physical=previous(project,side)
    rank,direction=residual.adoption.load_rank(project,side),residual.fixed.robust.frozen_raw(project,side)
    bank,(train,cal,*hold)=residual.source_roles(project,side,reuse_source_fit=side=="lora")
    data=cache(project,side,paths,parent,physical,teacher,bank,train,batch)
    del teacher
    guided=tuple(residual.fit(data,side,"complementary",branch) for branch in (0,1))
    del data
    models=(physical,guided)
    args=project,side,paths,parent,rank,direction,models,recognize,bank
    cal_scores=torch.cat(residual.evaluate(*args,cal,batch)[1:])
    if not len(cal_scores):
        raise ValueError("No supported IQ-only calibration")
    cuts=torch.quantile(cal_scores,torch.tensor([1.-v for v in residual.RATES]))
    compact.save(out/"guided-branch-residual.pt",dict(side=side,guide=HYPOTHESIS,actions=METHODS,dose=DOSE,cuts=cuts,
        models=[net.state_dict() for net in guided]))
    panes=[rename(residual.evaluate(*args,h,batch,cut=cuts)) for h in hold]
    dual.bench.write_json(out/"source-u.json",dict(side=side,fit=len(train),calibration=len(cal),hold=[len(h) for h in hold],
        panels=panes,dose=DOSE,actions=METHODS,elapsed_seconds=time.perf_counter()-start,
        claim="F-guided source-U-only. Both 1613 held physical panels already exposed by the prior method. No formal or validation data."))
    print("PAWR_GUIDED_BRANCH_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--batch",type=int,default=12)
    a=p.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch)
