"""Train independent branch corrections with complementary paired source residuals."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_symmetric_innovation as symmetric


cg, cross = symmetric.cg, symmetric.cross
adoption, fixed, study, prior, compact, dual, eq = (
    cg.adoption, cg.fixed, cg.study, cg.prior, cg.compact, cg.dual, cg.eq
)
SEED, STEPS = 2026121613, 2800
SIZES = (1800, 360, 450, 450)
DOSE, RATES = cg.DOSE, cg.RATES
BINS = 8
RECIPES = ("shared_target", "complementary")
READOUTS = ("legacy_rank", "shared_dura", "shared_gain", "shared_joint", "complement_dura",
            "complement_gain", "complement_joint", "complement_reliable_mix")
JOINTS = {3: (1, 2), 6: (4, 5), 7: (4, 5)}


def polar_frame(y):
    width = 32 if y.shape[-1] == 256 else 128
    norm = eq.power(y).sqrt().clamp_min(1e-7)
    observed = y.unflatten(-1, (-1, width)) / norm[:, None, None]
    phase = observed / observed.abs().clamp_min(.03)
    return width, norm, observed, phase


def bins(x):
    return x.unflatten(-1,(BINS,-1)).mean(-1)


def branch_features(y, end, middle):
    width, norm, observed, phase = polar_frame(y)
    recovered = end.unflatten(-1,(-1,width)) / norm[:,None,None,None]
    coarse = middle.unflatten(-1,(-1,width)) / norm[:,None,None,None]
    change = (recovered - observed[:,None]) * phase[:,None].conj()
    innovation = (recovered - coarse) * phase[:,None].conj()
    lag = (observed - F.pad(observed[...,:-1], (1,0))) * phase.conj()
    amplitude = observed.abs()[:,None].expand_as(change.real)
    forward = lag[:,None].expand_as(change)
    feature = torch.stack((bins(amplitude),bins(change.real),bins(change.imag),
        bins(innovation.real),bins(innovation.imag),bins(forward.real),bins(forward.imag),
        bins(change.abs()),bins(innovation.abs()),bins(recovered.abs())),2).clamp(-8.,8.)
    return feature, width, norm


def projecting_targets(y, clean, end, middle, anchor):
    width,norm,_,_=polar_frame(y)
    row=torch.arange(len(y),device=y.device)
    ref=end[row,anchor].unflatten(-1,(-1,width))
    truth=clean.unflatten(-1,(-1,width))
    paired=cg.fusion.oracle.clean.fit_without_window(truth,ref)
    phase = ref/ref.abs().clamp_min(.04*norm[:,None,None])
    local_physical=((paired-ref)*phase.conj()) / norm[:,None,None]
    residual = bins(local_physical)
    branch_step = ((end-middle).unflatten(-1,(-1,width))*phase[:,None].conj()) / norm[:,None,None,None]
    # Attribute only positively aligned innovation to the other frozen branch.
    other = eq.unit_direction(bins(branch_step).flip(1))
    component = (other.conj()*residual[:,None]).real.mean(-1,keepdim=True).clamp_min(0.)
    novelty = residual[:,None] - .75*component*other
    radial = novelty.real * residual.real.new_tensor((.35,1.))[None,:,None,None]
    tangent = novelty.imag * residual.real.new_tensor((1.,.15))[None,:,None,None]
    complementary=torch.complex(radial,tangent)
    shared=residual[:,None].expand_as(complementary)
    all_targets=torch.stack((shared,complementary),1)
    return torch.view_as_real(all_targets).clamp(-1.5,1.5)


class Branch(nn.Module):
    """Predict a signed coarse correction with only this branch's own IQ features."""

    def __init__(self):
        super().__init__()
        self.front = nn.Conv1d(10,48,5,padding=2)
        self.temporal = nn.Sequential(nn.SiLU(),nn.Conv1d(48,48,5,padding=4,dilation=2),
            nn.SiLU(),nn.Conv1d(48,48,5,padding=8,dilation=4),nn.SiLU())
        self.context = nn.Sequential(nn.Conv1d(48,48,3,padding=1),nn.SiLU())
        self.output = nn.Conv1d(96,3,1)

    def forward(self,x):
        n,_,windows,_=x.shape
        features = self.front(x.flatten(-2))
        local=features+self.temporal(features)
        between=self.context(local.unflatten(-1,(windows,BINS)).mean(-1))
        shared=between.repeat_interleave(BINS,dim=-1)
        out = self.output(torch.cat((local,shared),1)).unflatten(-1,(windows,BINS)).permute(0,2,3,1)
        return out[...,:2].tanh(),out[...,2].mean(-1)


@torch.no_grad()
def cache_fit(project,side,paths,parent,bank,rows,batch):
    clean=bank["clean"][rows.tolist()]
    planes=[]
    for scene,packets in enumerate(prior.prev.source_views(project,side,bank,rows)):
        for j in range(0,len(packets),batch):
            y=packets[j:j+batch].cuda()
            end,mid=paths(y)
            a=study.parent_index(y,end,mid,parent)
            x=branch_features(y,end,mid)[0]
            v=projecting_targets(y,clean[j:j+len(y)].cuda(),end,mid,a)
            # Clean observations train both branches to keep their original signal.
            if scene==0:
                v.zero_()
            if not bool(x.isfinite().all() and v.isfinite().all()):
                raise ValueError("Invalid same-side paired correction")
            planes.append((x.cpu().half(),v.cpu().half(),torch.full((len(y),),scene==0,dtype=torch.bool)))
        print("PAWR_BRANCH_TARGETS",side,scene,len(rows),flush=True)
    return tuple(torch.cat(v) for v in zip(*planes,strict=True))


def fit(data,side,recipe,branch):
    feature,target,clean=data
    r=RECIPES.index(recipe)
    torch.manual_seed(SEED+branch)
    rng=torch.Generator().manual_seed(SEED+branch)
    model=Branch().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0006,weight_decay=.006)
    for step in range(1,STEPS+1):
        ix=torch.randint(len(clean),(72,),generator=rng)
        x=feature[ix,branch].float().cuda()
        t=target[ix,r,branch].float().cuda()
        normalized=(t.square().sum(-1).mean(-1)+1e-9).sqrt()
        dist=~clean[ix].cuda()
        prediction,trust=model(x)
        rms=(prediction.square().sum(-1).mean(-1)+1e-9).sqrt()
        signed=(prediction*t).sum(-1).mean(-1)/(rms*normalized).clamp_min(1e-6)
        weight=(normalized/(normalized+.02))*dist[:,None]
        direction=(weight*(1.-signed.clamp(-1.,1.))).sum()/weight.sum().clamp_min(1e-6)
        fidelity=F.smooth_l1_loss(prediction,t,beta=.04)
        reliability=F.smooth_l1_loss(trust,(normalized/.03).log1p())
        clean_keep=(rms*(~dist)[:,None]).sum()/((~dist).sum().clamp_min(1)*rms.shape[-1])
        loss=fidelity+.18*direction+.12*reliability+.25*clean_keep
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        opt.step()
        if step in (1,900,1800,STEPS):
            print("PAWR_BRANCH_RESIDUAL_FIT",side,recipe,branch,step,float(loss.detach()),flush=True)
    return model.eval().requires_grad_(False)


def to_wave(coeff,ref,width):
    duration=coeff.shape[-2]
    z=coeff.transpose(-2,-1).reshape(-1,2,duration)
    values=F.interpolate(z,size=width,mode="linear",align_corners=False)
    values=values.reshape(*coeff.shape[:-2],2,width).transpose(-2,-1).contiguous()
    return torch.view_as_complex(values)*ref/ref.abs().clamp_min(1e-6)


def candidate_waves(y,ref,old_direction,end,middle,models,old_support):
    f,width,norm=branch_features(y,end,middle)
    local=ref.unflatten(-1,(-1,width))
    scale=eq.power(y.unflatten(-1,(-1,width))).sqrt()
    updates=[(old_direction-ref).unflatten(-1,(-1,width))]
    reliability=[]
    for a,b in models:
        s,wa=a(f[:,0])
        t,wb=b(f[:,1])
        d,g=eq.unit_direction(to_wave(s,local,width)),eq.unit_direction(to_wave(t,local,width))
        updates.extend((d,g,d+g))
        reliability.append(.2+.6*(wa-wb).sigmoid())
    mix=reliability[-1][...,None]
    updates.append(mix*updates[4]+(1.-mix)*updates[5])
    directions=torch.stack(updates,1)
    step=DOSE*eq.unit_direction(directions)*scale[:,None,:,None]
    nonzero=(eq.power(directions)>1e-14).all(1)
    safe=(step.abs()<=eq.AMP_CAP*local[:,None].abs()+1e-8).all(-1).all(1)
    valid=old_support&nonzero&safe
    out=local[:,None]+step*valid[:,None,:,None]
    dose=(eq.power(out-local[:,None]).sqrt()-DOSE*scale[:,None]*valid[:,None]).abs()
    if not bool(out.isfinite().all()) or (dose/norm[:,None,None]).amax()>1e-6:
        raise ValueError("Independent residual candidates changed the common window dose")
    return out.flatten(-2),valid


@torch.no_grad()
def learned_waves(y,paths,parent,rank,direction,models):
    end,mid=paths(y)
    _,ref,previous,old,old_support,_,score,_,_=adoption.observe(
        y,lambda _: (end,mid),parent,direction,rank,gate_features=False)
    actions,supported=candidate_waves(y,ref,previous,end,mid,models,old_support)
    width=y.shape[-1]//supported.shape[-1]
    mask=supported.repeat_interleave(width,dim=1)
    legacy=torch.where(mask[:,None],old,ref[:,None])
    return end,ref,actions,legacy,supported,score[:,1],previous,old_support


@torch.no_grad()
def evaluate(project,side,paths,parent,rank,direction,models,reader,bank,rows,batch,cut=None):
    calibration=cut is None
    old_cut=cg.cross.previous.cutoff(project,side)
    classes=dual.identity.CLASSES_PER_SIDE[side]
    if not calibration:
        clean=bank["clean"][rows.tolist()]
        target=torch.cat([reader(v.cuda()) for v in clean.split(batch)]).argmax(1)
        pawr,amp,dose,limit=compact.teacher(project,side)
    result=[]
    for scene,waves in enumerate(prior.prev.source_views(project,side,bank,rows)):
        pieces=[]
        for j in range(0,len(waves),batch):
            y=waves[j:j+batch].cuda()
            end,ref,actions,legacy,support,score,previous,old_support=learned_waves(
                y,paths,parent,rank,direction,models)
            active=support.any(1)
            if calibration:
                pieces.append(score[active].cpu())
                continue
            native=end[:,0 if side=="wisig" else 1]
            previous=torch.where(((score>old_cut)&old_support.any(1))[:,None],previous,ref)
            controls=torch.stack((ref,native,compact.forward(pawr,amp,dose,limit,y),previous),1)
            all_waves=torch.cat((controls,actions,legacy),1)
            logits=study.classified(reader,all_waves,batch,classes)
            hit=logits.argmax(2)==target[j:j+len(y),None]
            reference = ref.unflatten(-1,(-1,y.shape[-1]//support.shape[-1]))
            target_wave = cg.fusion.oracle.clean.fit_without_window(
                clean[j:j+len(y)].cuda().unflatten(-1,(-1,reference.shape[-1])),reference)
            residual = target_wave-reference
            edits=(actions-ref[:,None]).unflatten(-1,(-1,reference.shape[-1]))
            angle = (edits*residual[:,None].conj()).real.mean(-1)
            angle = angle/(eq.power(edits)*eq.power(residual[:,None])).clamp_min(1e-18).sqrt()
            angle=(angle*support[:,None]).sum(-1)/support.sum(-1).clamp_min(1)[:,None]
            pieces.append(tuple(v.cpu() for v in (hit,support.sum(1),score,angle)))
        print("PAWR_BRANCH_RESIDUAL_EVAL",side,"cal" if calibration else "held",scene,len(rows),flush=True)
        if calibration:
            result.append(torch.cat(pieces))
        else:
            result.append(summarize(*[torch.cat(z) for z in zip(*pieces,strict=True)],cut))
    return result


def summarize(hit,windows,score,angle,cut):
    ref,native,pawr,previous=hit[:,:4].T
    option=hit[:,4:4+len(READOUTS)]
    old=hit[:,4+len(READOUTS):]
    available=windows>0
    active=torch.where(available)[0]
    rank=active[score[active].argsort(descending=True,stable=True)]
    everyone=torch.ones_like(ref)
    compare=fixed.robust.compare
    possible=available&~ref
    old_opportunity=old.any(1)
    refined=option[:,4:].any(1)
    exclusive={}
    for k,(d,g) in JOINTS.items():
        exclusive[READOUTS[k]]=int((possible&~old_opportunity&~option[:,d]&~option[:,g]&option[:,k]).sum())
    results={}
    for i,rate in enumerate(RATES):
        matched=torch.zeros_like(ref)
        matched[rank[:round(rate*len(ref))]]=True
        regimes=results[str(rate)]={}
        for label,write in (("matched",matched),("calibrated",available&(score>cut[i])),("all",available)):
            block=regimes[label]=dict(writes=int(write.sum()),windows=int(windows[write].sum()),modes={})
            for j,name in enumerate(READOUTS):
                action=option[:,j]
                final=torch.where(write,action,ref)
                block["modes"][name]=dict(correct=int(final.sum()),vs_reference=compare(action,ref,write),
                    vs_native=compare(final,native,everyone),vs_pawr=compare(final,pawr,everyone),
                    vs_previous=compare(final,previous,everyone),vs_legacy=compare(action,option[:,0],write),
                    vs_dura=compare(action,option[:,JOINTS[j][0]],write) if j in JOINTS else None,
                    vs_gain=compare(action,option[:,JOINTS[j][1]],write) if j in JOINTS else None,
                    signed_alignment=float((angle[:,j]*write).sum()/write.sum().clamp_min(1)))
    return dict(rows=len(ref),active=len(active),native=int(native.sum()),pawr=int(pawr.sum()),reference=int(ref.sum()),
        previous=int(previous.sum()),oracle_legacy=int((possible&old_opportunity).sum()),
        oracle_plus_shared=int((possible&(old_opportunity|option[:,1:4].any(1))).sum()),
        oracle_all=int((possible&(old_opportunity|option[:,1:].any(1))).sum()),
        complementary_unique=int((possible&~old_opportunity&refined).sum()),joint_exclusive=exclusive,rates=results)


def source_roles(project, side, reuse_source_fit):
    diag=cg.profile
    op=symmetric.opportunity
    prior_roles=((cg.cross.SIZES,cg.cross.SEED),(cg.fusion.SIZES,cg.fusion.SEED),
                 (diag.SIZES,diag.SEED),(cg.SIZES,cg.SEED))
    exclude=prior_roles+((op.SIZES,op.SEED),(symmetric.SIZES,symmetric.SEED))
    if not reuse_source_fit:
        return adoption.source(project,side,sizes=SIZES,seed=SEED,exclude_adoption=True,exclude_partitions=exclude)
    training,(rank,cal)=adoption.source(project,side,sizes=op.SIZES,seed=op.SEED,exclude_adoption=True,
        exclude_partitions=prior_roles,selected_roles=(0,2))
    unseen,hold=adoption.source(project,side,sizes=SIZES[-2:],seed=SEED,exclude_adoption=True,
        exclude_partitions=exclude)
    if np.intersect1d(training["physical_u_rows"],unseen["physical_u_rows"]).size:
        raise ValueError("Reused fit and calibration intersect the new holdouts")
    n=len(training["clean"])
    bank=dict(clean=torch.cat((training["clean"],unseen["clean"])),
        physical_u_rows=np.concatenate((training["physical_u_rows"],unseen["physical_u_rows"])),
        source_group_rows=np.concatenate((training["source_group_rows"],unseen["source_group_rows"])))
    return bank,(rank,cal,*tuple(rows+n for rows in hold))


def run(project,side,out,batch,reuse_source_fit=False):
    start=time.perf_counter()
    paths,parent=prior.source_parent(project,side)
    recognize=dual.identity.reader(project,side)
    study.smoke(paths,parent,recognize,side)
    rank,direction=adoption.load_rank(project,side),fixed.robust.frozen_raw(project,side)
    artificial=torch.randn(2,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
    with torch.no_grad():
        temporary=[(Branch().cuda().eval(),Branch().cuda().eval()) for _ in RECIPES]
        end,mid=paths(artificial)
        own=branch_features(artificial,end,mid)[0]
        for k in (0,1):
            absent = torch.zeros_like(end)
            absent[:,k]=end[:,k]
            separate = torch.zeros_like(mid)
            separate[:,k]=mid[:,k]
            torch.testing.assert_close(branch_features(artificial,absent,separate)[0][:,k],own[:,k])
        result=learned_waves(artificial,paths,parent,rank,direction,temporary)
        if result[2].shape!=(len(artificial),len(READOUTS),artificial.shape[-1]):
            raise ValueError("Bad independently trained branch candidate IQ layout")
        del temporary
    print("PAWR_BRANCH_RESIDUAL_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    bank,(train,cal,*hold)=source_roles(project,side,reuse_source_fit)
    print("PAWR_BRANCH_RESIDUAL_SOURCE_ROLES",side,reuse_source_fit,len(train),len(cal),[len(h) for h in hold],flush=True)
    data=cache_fit(project,side,paths,parent,bank,train,batch)
    models=[tuple(fit(data,side,recipe,k) for k in (0,1)) for recipe in RECIPES]
    del data
    args=project,side,paths,parent,rank,direction,models,recognize,bank
    cal_scores=torch.cat(evaluate(*args,cal,batch)[1:])
    if not len(cal_scores):
        raise ValueError("No jointly supported source calibration edits")
    cuts=torch.quantile(cal_scores,torch.tensor([1.-r for r in RATES]))
    compact.save(out/"branch-residual.pt",dict(side=side,recipes=RECIPES,actions=READOUTS,dose=DOSE,cuts=cuts,
        branches=[[net.state_dict() for net in arm] for arm in models]))
    panels=[evaluate(*args,h,batch,cut=cuts) for h in hold]
    dual.bench.write_json(out/"source-u.json",dict(side=side,fit=len(train),calibration=len(cal),hold=[len(h) for h in hold],
       panels=panels,dose=DOSE,actions=READOUTS,reused_fit_and_calibration=reuse_source_fit,elapsed_seconds=time.perf_counter()-start,
       claim="Separate branch heads trained from paired IQ without a reader. Frozen clean pseudo identity for held diagnostics only."))
    print("PAWR_BRANCH_RESIDUAL_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--batch",type=int,default=12)
    p.add_argument("--reuse-source-fit",action="store_true")
    a=p.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch,a.reuse_source_fit)
