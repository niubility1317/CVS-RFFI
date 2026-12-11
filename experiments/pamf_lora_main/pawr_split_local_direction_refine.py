"""Fit internal branch changes to the local write, then learn paired fusion utility."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_native_branch_refine as native


q, DOSE, RATES = native.q, native.DOSE, native.RATES
SEED, BRANCH_STEPS, HEAD_STEPS = 2026121733, 1600, 2200
FAMILIES = tuple(f"{stage}_{assignment}" for stage in native.FAMILIES for assignment in ("dura_radius","gain_radius"))
ARMS = native.ARMS
READOUTS = ("physical", "observed_direction", "learned", "balanced", "guarded")
CLASS_WEIGHTS = (4., 6.)


def stable_unit(z, floor):
    power = z.abs().square().mean(-1, keepdim=True)
    return z / torch.maximum(power, floor.square()).sqrt()


def projections(z, phase):
    parallel = (z * phase.conj()).real * phase
    return parallel, z - parallel


@torch.no_grad()
def align_pair(clean, ref, width):
    """Choose alignment using the complementary windows of this packet."""
    padded = F.pad(clean, (2,2))
    columns = padded.unfold(-1, clean.shape[-1], 1).unflatten(-1, (-1,width))
    block = ref.unflatten(-1, (-1,width))
    dot = (columns.conj() * block[:,None]).sum(-1)
    energy = columns.abs().square().sum(-1)
    even = torch.arange(block.shape[-2], device=ref.device).remainder(2).eq(0)
    folds = torch.stack((even,~even)).T.to(dtype=ref.real.dtype)
    fit_dot = dot @ folds.to(dtype=dot.dtype)
    fit_energy = energy @ folds
    ref_energy = block.abs().square().sum(-1) @ folds
    quality = fit_dot.abs() / (fit_energy * ref_energy[:,None]).clamp_min(1e-8).sqrt()
    offset_penalty = quality.new_tensor((.014,.007,0.,.007,.014))
    score = quality - offset_penalty[None,:,None]
    best = score.argmax(1, keepdim=True)
    coef = (fit_dot/fit_energy.clamp_min(1e-8)).gather(1,best).squeeze(1)
    strength = quality.gather(1,best).squeeze(1)
    # Reverse the fit fold for prediction on the excluded windows.
    fold = even.long()
    chosen = best.squeeze(1)[:,fold]
    use = columns.gather(1, chosen[:,None,:,None].expand(-1,1,-1,width)).squeeze(1)
    return use * coef[:,fold,None], strength[:,fold]


def local_objective(y, first, final, target, base_first, base_final, clean, *, early, side):
    width = 32 if side == "wisig" else 128
    y, first, final, target, base_first, base_final = (
        a.reshape(len(a),-1) for a in (y,first,final,target,base_first,base_final))
    level = q.eq.power(y).clamp_min(1e-8).sqrt()
    amplitude = q.eq.power(y.unflatten(-1,(-1,width))).clamp_min(1e-8).sqrt()
    before, after = (y,first) if early else (first,final)
    d = 0.
    for ref in (y, base_final):
        desired, quality = align_pair(target, ref, width)
        block = ref.unflatten(-1,(-1,width))
        phase = block / block.abs().clamp_min(1e-7)
        correction = q.stage.relative_stage(ref, before, after, width, level)
        needed = (desired-block)/amplitude[...,None]
        need = projections(needed,phase)
        estimate = projections(correction,phase)
        reliable = (~clean[:,None]) * ((quality-.12)/.48).clamp(0,1)
        scale = (.025*amplitude)[...,None]
        part = []
        for proposed, truth in zip(estimate,need,strict=True):
            unit = stable_unit(proposed,scale)
            along = (unit*truth.conj()).real.mean(-1)
            effect = 2.*along - DOSE*unit.abs().square().mean(-1)
            # Limit the influence of an uncertain or abnormally large paired residual.
            part.append(F.softplus(-3.*effect.clamp(-2.,2.)).mul(reliable).sum()/reliable.sum().clamp_min(1))
        d += .5*(part[0]+part[1])
    unchanged = (final-base_final).abs().square().mean(-1)/level.square()
    if early:
        unchanged = unchanged + .5*(first-base_first).abs().square().mean(-1)/level.square()
    trust = (unchanged*torch.where(clean, 80., 1.5)).mean()
    return d + trust


@torch.no_grad()
def candidates(y, ref, end, mid, support):
    width = y.shape[-1]//support.shape[-1]
    anchor = ref.unflatten(-1,(-1,width))
    phase = anchor / anchor.abs().clamp_min(1e-7)
    level = q.eq.power(y).sqrt().clamp_min(1e-7)
    radius = DOSE*q.eq.power(y.unflatten(-1,(-1,width))).sqrt()
    pieces = []
    for d_early, g_early in ((True,True),(True,False),(False,True),(False,False)):
        branches = []
        for branch, early in enumerate((d_early,g_early)):
            mode = 1 if early else 2
            before = y[:,None] if early else mid[:,(0,mode),branch]
            after = (mid if early else end)[:,(0,mode),branch]
            delta = q.stage.relative_stage(ref[:,None],before,after,width,level[:,None])
            branches.append(projections(delta,phase[:,None]))
        for r in (0,1):
            d0,d1 = branches[0][r].unbind(1)
            g0,g1 = branches[1][1-r].unbind(1)
            pieces.append((d0,d1,g0,g1))
    basis = torch.stack([torch.stack(v,1) for v in pieces],1)
    alive = (q.eq.power(basis).sqrt()>1e-5*level[:,None,None,None]).all(2)
    d0,d1,g0,g1 = q.eq.unit_direction(basis).unbind(2)
    mix = torch.stack((d0+g0,d1+g0,d0+g1,d1+g1,d1,g1),2)
    delta = q.eq.unit_direction(mix)*radius[:,None,None,:,None]
    within = (delta.abs() <= q.eq.AMP_CAP*anchor[:,None,None].abs()+1e-8).all(-1).all(2)
    usable = support[:,None]&alive&within
    # Each matched comparison uses the same windows for every action and branch ablation.
    common = usable.all(1)
    delta = delta*common[:,None,None,:,None]
    wave = ref[:,None,None]+delta.flatten(-2)
    actual = q.eq.power((wave-ref[:,None,None]).unflatten(-1,(-1,width))).sqrt()
    error = (actual-radius[:,None,None]*common[:,None,None]).abs()/level[:,None,None,None]
    if not bool(delta.isfinite().all()) or error.amax()>1e-6:
        raise ValueError("Unequal local-direction candidate dose")
    return wave, common


def evidence(y,ref,wave,support,adoption):
    width = y.shape[-1]//support.shape[-1]
    n = q.eq.power(y).clamp_min(1e-8)
    h,residual,drift = q.cg.cross.crossfit(y,ref,width)
    delta = wave[:,:,(0,3,4,5)]-ref[:,None,None]
    predicted = (q.cg.cross.delays(delta)*h[:,None,None]).sum(-1).unflatten(-1,(-1,width))
    residual = residual.unflatten(-1,(-1,width))
    merit = (2.*(residual[:,None,None]*predicted.conj()).real-predicted.abs().square()).mean(-1)
    merit = merit/(DOSE*n[:,None,None,None])
    z = delta.unflatten(-1,(-1,width))
    phase = ref.unflatten(-1,(-1,width))
    amplitude = (z*phase[:,None,None].conj()).real.abs().mean(-1)/(DOSE*n[:,None,None,None])
    r = q.eq.power(residual)/n[:,None]
    grid = torch.cat((merit,amplitude),2).transpose(2,3)
    levels = torch.stack((r,drift[:,None].expand_as(r),adoption[:,None].expand_as(r)),dim=-1)
    return torch.cat((grid,levels[:,None].expand(-1,len(FAMILIES),-1,-1)),dim=-1).clamp(-16,16).half()


@torch.no_grad()
def observe(y,state,adapted):
    end,mid = native.traces(state[0],adapted,y)
    refs, menu, _, _, support, adoption, clean = q.observe(y, lambda _: (end[:,0],mid[:,0]), *state[1:])
    reference = refs[:,1]
    wave, common = candidates(y,reference,end,mid,support)
    width = y.shape[-1]//common.shape[-1]
    split = ((menu[:,2]-reference)*(DOSE/q.DOSE)).unflatten(-1,(-1,width))
    split = reference+(split*common[...,None]).flatten(-2)
    actual=q.eq.power((split-reference).unflatten(-1,(-1,width))).sqrt()
    expected=DOSE*q.eq.power(y.unflatten(-1,(-1,width))).sqrt()*common
    level=q.eq.power(y).clamp_min(1e-8).sqrt()[:,None]
    if ((actual-expected).abs()/level).amax()>1e-6:
        raise ValueError("Residual split must use the matched reference, dose and windows")
    return refs,wave,split,evidence(y,reference,wave,common,adoption[:,1]),common,adoption[:,1],clean


@torch.no_grad()
def collect(project,side,state,adapted,reader,bank,rows,batch,role):
    paired = bank["clean"][rows.tolist()]
    label = torch.cat([reader(x.cuda()).argmax(1) for x in paired.split(batch)])
    if role=="hold":
        pa,amp,dose,limit = q.compact.teacher(project,side)
    panes=[]
    for v, packets in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        parts=[]
        for i in range(0,len(rows),batch):
            y=packets[i:i+batch].cuda()
            refs,wave,split,feat,s,a,cl=observe(y,state,adapted)
            raw,ref,dura,gain = refs.unbind(1)
            fields = (raw,ref,split)
            if role=="hold":
                fixed=q.compact.forward(pa,amp,dose,limit,y)
                fields += (dura if side=="wisig" else gain,fixed)
            wave = wave.flatten(1,2) if role=="hold" else wave[:,:,(3,4,5)].flatten(1,2)
            iq = torch.cat((torch.stack(fields,1),wave),1)
            logits=q.study.classified(reader,iq,batch,q.dual.identity.CLASSES_PER_SIDE[side])
            target=label[i:i+len(y)]
            hit=(logits.argmax(2)==target[:,None])
            margin=q.cg.fusion.stage.target_margin(logits,target)
            if not bool(margin.isfinite().all()):
                raise ValueError("Invalid paired counterfactual reader margin")
            parts.append(tuple(t.cpu() for t in (feat,s,a,cl,hit,margin)))
        panes.append(tuple(torch.cat(p) for p in zip(*parts,strict=True)))
        print("PAWR_LOCAL_DIRECTION_CACHE",side,role,v,len(rows),flush=True)
    return panes


class Rank(nn.Module):
    def __init__(self):
        super().__init__()
        self.window=nn.Sequential(nn.LayerNorm(11),nn.Linear(11,32),nn.SiLU(),nn.Linear(32,24))
        self.focus=nn.Linear(24,1)
        self.out=nn.Sequential(nn.LayerNorm(48),nn.Linear(48,44),nn.SiLU(),nn.Linear(44,5))

    def forward(self,f,support):
        x=self.window(f)
        active=support[:,None,:,None]
        count=active.sum(2).clamp_min(1)
        average=(x*active).sum(2)/count
        attention=self.focus(x).masked_fill(~active,-1.e4).softmax(2)
        focused=(x*attention*active).sum(2)
        return self.out(torch.cat((average,focused),2))


def scores(output):
    win,harm=(output[...,:2]-output.new_tensor(CLASS_WEIGHTS).log()).sigmoid().unbind(-1)
    utility=win-1.6*harm+.10*output[...,2]
    balanced=win-2.*harm+.08*output[...,2]+.16*output[...,3:5].amin(-1)
    return utility,balanced


def fit_head(panes,side,limit):
    f,s,a,_,h,m=(torch.cat(p) for p in zip(*panes,strict=True))
    eligible=s.any(1)&(torch.arange(len(s))>=len(panes[0][0]))
    rows=torch.where(eligible)[0]
    admitted=torch.where(eligible&(a>limit))[0]
    joint=h[:,3:].unflatten(1,(len(FAMILIES),3))[...,0]
    move=joint.long()-h[:,2:3].long()
    target=m[:,3:].unflatten(1,(len(FAMILIES),3))
    distance=((target[...,0]-m[:,2:3])/.16).asinh()
    branch=((target[...,0:1]-target[...,1:3])/.16).asinh()
    rare=torch.where(eligible&(move!=0).any(1))[0]
    if not (len(rows) and len(admitted)):
        raise ValueError("No supported same-source head examples")
    model=Rank().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.012)
    rng=torch.Generator().manual_seed(SEED)
    sample=lambda v,n:v[torch.randint(len(v),(n,),generator=rng)]
    for step in range(1,HEAD_STEPS+1):
        core=torch.cat((sample(rows,48),sample(admitted,40)))
        use=torch.cat((core,sample(rare,24))) if len(rare) else core
        z=model(f[use].float().cuda(),s[use].cuda())
        change=move[use].cuda()
        event=torch.stack((change>0,change<0),-1).float()
        n=len(core)
        ce=F.binary_cross_entropy_with_logits(z[:n,:,:2],event[:n],pos_weight=z.new_tensor(CLASS_WEIGHTS))
        mb=F.smooth_l1_loss(z[:n,:,2],distance[core].cuda())
        ab=F.smooth_l1_loss(z[...,3:5],branch[use].cuda())
        value=scores(z)[1]
        gt=change[:,:,None]>change[:,None,:]
        pair=(F.softplus(.05+value[:,None,:]-value[:,:,None])*gt).sum()/gt.sum().clamp_min(1)
        loss=ce+.48*mb+.52*ab+.52*pair
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in (1,1100,HEAD_STEPS):
            print("PAWR_LOCAL_DIRECTION_HEAD",side,step,len(rows),len(admitted),len(rare),float(loss.detach()),flush=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def forecast(model,pane,batch):
    f,s,*_=pane
    z=torch.cat([model(a.cuda().float(),b.cuda()).cpu() for a,b in zip(f.split(batch),s.split(batch),strict=True)])
    direct, balanced=scores(z)
    selected=balanced.argmax(1)
    row=torch.arange(len(z))
    # Penalize the weaker of the two expected ablation effects for the safety readout.
    confident=balanced[row,selected]+.10*z[row,selected,3:5].amin(1)
    physical=(f[:,:,:,1].float()*s[:,None]).sum(-1).argmax(1)
    return physical,direct.argmax(1),selected,confident


def calibrate(model,panes,batch,limit):
    merit, effect=[],[]
    for p in panes[1:]:
        _,s,a,_,hit,_=p
        _,_,assignment,score=forecast(model,p,batch)
        active=s.any(1)&(a>limit)
        chosen=hit[:,3:].unflatten(1,(len(FAMILIES),3))[torch.arange(len(hit)),assignment,0]
        merit.append(score[active])
        effect.append(chosen[active].long()-hit[active,2].long())
    m,y=torch.cat(merit),torch.cat(effect)
    if not len(m) or not bool(m.isfinite().all()):
        raise ValueError("Expected finite guard calibration from own source")
    cuts=torch.cat((m.quantile(torch.tensor([0.,.25,.5,.75,.9])),m.amax()[None]+.001))
    best=None
    for cut in cuts:
        use=m>cut
        wins=int((use&(y>0)).sum())
        harms=int((use&(y<0)).sum())
        grade=(wins-2*harms,-harms,int(use.sum()))
        if best is None or grade>best[0]:
            best=grade,dict(cut=float(cut),wins=wins,harms=harms,switched=int(use.sum()),eligible=len(m))
    return best[1]


def summarize(model,pane,batch,threshold,raw_cut,tuning):
    _,s,a,clean,hit,_=pane
    raw,ref,split,baseline,pawr=hit[:,:5].T
    wave=hit[:,5:].unflatten(1,(len(FAMILIES),len(ARMS)))
    physical,direct,balanced,score=forecast(model,pane,batch)
    ids=torch.arange(len(hit))
    all_rows=torch.ones_like(ref)
    valid=s.any(1)
    old=wave[:,:,0].any(1)
    new=wave[:,:,3].any(1)
    only=~wave[:,:,(0,1,2,4,5)].flatten(1).any(1)&~split&new
    stats={"count":len(hit),"native":int(baseline.sum()),"pawr":int(pawr.sum()),"ref":int(ref.sum()),
           "windows":int(s.sum()),"supported":int(valid.sum()),
           "oracle_original":int((~ref&valid&old).sum()),"oracle_refined":int((~ref&valid&new).sum()),
           "oracle_new":int((~ref&valid&~old&new).sum()),"oracle_lost":int((~ref&valid&old&~new).sum()),
           "oracle_joint_unique":int((~ref&valid&only).sum()),"coverage":{}}
    cmp=q.ratio.residual.fixed.robust.compare
    for i,rate in enumerate(RATES):
        stats["coverage"][str(rate)]=page={}
        writes=(("fixed",valid&(a>threshold[i])),("matched",q.stage.ranked_write(valid,a,rate)))
        for mode,write in writes:
            stay=torch.where(clean>=raw_cut,raw,ref)
            detail=page[mode]={"writes":int(write.sum()),"readouts":{},"candidates":{}}
            def record(chosen):
                final=torch.where(write,chosen,stay)
                return dict(vs_ref=cmp(chosen,ref,write),vs_native=cmp(final,baseline,all_rows),
                            vs_pawr=cmp(final,pawr,all_rows),vs_physical=cmp(chosen,split,write))
            def contrast(selected, both_used):
                original, upgraded_dura, upgraded_gain, both, dura, gain=selected.T
                chosen=torch.where(both_used,both,split)
                active=write&both_used
                return record(chosen)|dict(refined=int(active.sum()),vs_original=cmp(both,original,active),
                    upgrade_dura=cmp(both,upgraded_gain,active),upgrade_gain=cmp(both,upgraded_dura,active),
                    vs_dura_only=cmp(both,dura,active),vs_gain_only=cmp(both,gain,active))
            detail["readouts"]["physical"]=record(split)
            for name,choice in zip(READOUTS[1:],(physical,direct,balanced,balanced),strict=True):
                used=score>tuning["cut"] if name=="guarded" else all_rows
                detail["readouts"][name]=contrast(wave[ids,choice],used)|dict(
                    action_ct=torch.bincount(choice[write&used],minlength=len(FAMILIES)).tolist())
            for name,selected in zip(FAMILIES,wave.unbind(1),strict=True):
                detail["candidates"][name]=contrast(selected,all_rows)
    return stats


def run(project,side,out,batch):
    start=time.perf_counter()
    paths,parent=q.prior.source_parent(project,side)
    reader=q.dual.identity.reader(project,side)
    q.study.smoke(paths,parent,reader,side)
    state=(paths,parent,q.ratio.adoption.load_rank(project,side),q.ratio.residual.fixed.robust.frozen_raw(project,side),
           q.ratio.load_paths(project,side),q.m.frozen_gates(project,side),q.cg.cross.previous.cutoff(project,side))
    frozen=torch.load(project/"runs"/native.previous.audit.PARENT/side/"stage-selector.pt",map_location="cpu",weights_only=True)
    if frozen["side"]!=side or tuple(frozen["names"])!=q.NAMES or frozen["dose"]!=q.DOSE:
        raise ValueError("Expected own-source frozen write thresholds")
    threshold=frozen["threshold"][:,q.ADOPT.index("clean_opportunity")]
    raw_cut=frozen["clean_cut"][0]
    torch.manual_seed(SEED)
    adapted=native.models()
    with torch.no_grad():
        y=torch.randn(2,256 if side=="wisig" else 8192,device="cuda",dtype=torch.complex64)
        end,mid=native.traces(paths,adapted,y)
        exact_end,exact_mid=paths(y)
        torch.testing.assert_close(end,exact_end[:,None].expand_as(end),rtol=3e-5,atol=3e-6)
        torch.testing.assert_close(mid,exact_mid[:,None].expand_as(mid),rtol=3e-5,atol=3e-6)
        _,wave,_,feat,s,*_=observe(y,state,adapted)
        z=Rank().cuda()(feat.float(),s)
        if wave.shape!=(2,len(FAMILIES),len(ARMS),y.shape[-1]) or not bool(z.isfinite().all()):
            raise ValueError("Unexpected real-checkpoint local-direction candidates")
    print("PAWR_LOCAL_DIRECTION_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    bank,fit,tune,held,panels=native.partition_roles(project,side,hold_seed=SEED)
    order=fit[np.random.default_rng(native.SEED).permutation(len(fit))]
    branch_rows,head_rows=order[:900],order[900:1500]
    groups=bank["source_group_rows"][tune]
    keys=np.unique(groups)
    rng=np.random.default_rng(SEED)
    tune=np.concatenate([rng.choice(tune[groups==key],240//len(keys),replace=False) for key in keys])
    if len(tune)!=240:
        raise ValueError("Expected balanced own-source calibration roles")
    loss=native.train(paths,adapted,native.fit_cache(project,side,paths,bank,branch_rows,batch),side,
                      objective=local_objective,steps=BRANCH_STEPS,seed=SEED)
    adapted.eval().requires_grad_(False)
    args=(project,side,state,adapted,reader)
    bound=float(threshold[RATES.index(.20)])
    model=fit_head(collect(*args,bank,head_rows,batch,"fit"),side,bound)
    tuning=calibrate(model,collect(*args,bank,tune,batch,"tune"),batch,bound)
    q.compact.save(out/"local-direction-refine.pt",dict(side=side,adapters=adapted.state_dict(),rank=model.state_dict(),
        threshold=threshold,raw_cut=raw_cut,tuning=tuning,dose=DOSE,families=FAMILIES,arms=ARMS))
    records=[[summarize(model,p,batch,threshold,raw_cut,tuning) for p in collect(*args,held,r,batch,"hold")]
             for r in panels]
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,branch_fit=len(branch_rows),head_fit=len(head_rows),
        tune=len(tune),hold=[len(r) for r in panels],dose=DOSE,families=FAMILIES,arms=ARMS,readouts=READOUTS,
        loss=loss,tuning=tuning,panels=records,elapsed_seconds=time.perf_counter()-start,
        claim="Own-side U, paired IQ branch fitting, frozen-head pseudo supervision for fusion, exposed LoRa replay."))
    print("PAWR_LOCAL_DIRECTION_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--batch",type=int,default=12)
    a=p.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch)
