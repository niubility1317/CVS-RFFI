"""Train same-packet fusion against intact and equal-dose single-branch counterfactuals."""

import argparse
from copy import deepcopy
from functools import partial
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_anchored_turn as turn
from . import pawr_split_endpoint_transport as endpoint
from . import pawr_split_branch_utility as utility


component, route, mix, native, q = turn.component, turn.route, turn.mix, turn.native, turn.q
DOSE, RATES = turn.DOSE, turn.RATES
SEED, BRANCH_STEPS, STEPS = 2026121813, 550, 2100
OPTIONS = ("direct_a", "split", "paired", "gain_weighted", "dura_weighted",
           "both_early", "both_late", "refined", "bounded_refined")
POLICIES = ("rank", "marginal", "guarded", "rank_quarter", "marginal_quarter")
FEATURES = 14


class StabilityEdit(nn.Module):
    """Learn a zero-initialized, context-gated change to an otherwise fixed native stage."""

    def __init__(self, parent, inputs, outputs, spectral):
        super().__init__()
        self.parent = parent.eval().requires_grad_(False)
        self.spectral = spectral
        mode = "circular" if spectral else "zeros"
        self.project = nn.Conv1d(inputs, 24, 1)
        self.context = nn.Conv1d(24, 24, 7, dilation=2, padding=6, padding_mode=mode, groups=24)
        self.adjust = nn.Conv1d(48, outputs, 1)
        nn.init.zeros_(self.adjust.weight)
        nn.init.zeros_(self.adjust.bias)

    def forward(self, x):
        features = F.silu(self.project(x))
        neighborhood = F.silu(self.context(features))
        correction = self.adjust(torch.cat((features, neighborhood), 1)).tanh()
        if self.spectral:
            credibility = (.35+.65*(-.6*(x[:, 2:3]-x[:, 5:6]).abs()).exp())
        else:
            residual = x[:, 6:8]
            local_power = F.avg_pool1d(residual.square().sum(1, keepdim=True), 9, stride=1, padding=4)
            credibility = .35+.65*local_power.sqrt().tanh()
        return self.parent(x)+.32*credibility*correction


def refinement(parent):
    shapes = dict(dura_early=(11,2,False), dura_late=(11,3,False),
                  gain_early=(8,1,True), gain_late=(8,2,True))
    return nn.ModuleDict({key:StabilityEdit(deepcopy(parent[key]), *dims) for key,dims in shapes.items()}).cuda()


def weighted(dura, gain, share=.50):
    d = q.eq.unit_direction(dura)
    g = q.eq.unit_direction(gain)
    return torch.stack((share*d+(1.-share)*g, d, g),1)


@torch.no_grad()
def iq_features(y, ref, wave, support, a, cl, threshold, width):
    base, context = route.describe(y,ref,wave,support,a,cl,threshold,width,arms=(0,1,2))
    r = ref.unflatten(-1,(-1,width))
    d = wave.unflatten(-1,(-1,width)) - r[:,None,None]
    h = q.eq.unit_direction(d)
    joint, dura, gain = h.unbind(2)
    phase = r/r.abs().clamp_min(.035*q.eq.power(r).clamp_min(1e-8).sqrt()[...,None])
    direction = joint * phase[:,None].conj()
    raw = (y-ref).unflatten(-1,(-1,width))
    unit = q.eq.unit_direction(raw)
    in_phase = mix.correlations(joint,unit[:,None])
    agreement = mix.correlations(dura,gain)
    drift = (joint[...,1:]*joint[...,:-1].conj()).mean(-1)
    extra = torch.stack((in_phase, agreement, direction.real.square().mean(-1),
                         direction.imag.square().mean(-1), drift.real, drift.imag), -1)
    return torch.cat((base,extra.clamp(-8.,8.).half()),-1), context


@torch.no_grad()
def observe(y, modules, state, paired, threshold):
    refs, split, continuous, (axes, _, _, _, _), support, a, cl = utility.unfold_input(y,modules,state,paired)
    d0, dt, d1, _ = (axes[:,:,0,i] for i in range(4))
    g0, gt, _, g1 = (axes[:,:,1,i] for i in range(4))
    direct = weighted(d0,gt)
    clean_d = turn.turn(d0,d1,.28)
    clean_g = turn.turn(gt,g1,.28)
    refined = weighted(d1,g1)
    bounded = weighted(clean_d,clean_g)
    menu = (direct,split,continuous,weighted(d0,gt,.30),weighted(d0,gt,.70),
            weighted(d0,g0),weighted(dt,gt),refined,bounded)
    controls = (*turn.component_controls(direct,refined), *turn.component_controls(direct,bounded))
    duplicates = tuple(z[:,None].expand(-1,3,-1,-1) for z in controls)
    ref = refs[:,1]
    wave, support, _ = component.render(y,ref,torch.stack((*menu,*duplicates),1),support)
    candidates = wave[:,:len(OPTIONS)]
    f,context = iq_features(y,ref,candidates,support,a,cl,threshold,axes.shape[-1])
    return refs,candidates,wave[:,len(OPTIONS):,0],f,context,support,a,cl


class MarginalHead(nn.Module):
    """Separate expected gains and flips for the same switch and two branch removals."""

    def __init__(self, features=FEATURES):
        super().__init__()
        self.features = nn.Sequential(nn.LayerNorm(2*features), nn.Linear(2*features,36),nn.SiLU(),
                                      nn.Linear(36,32),nn.SiLU())
        self.window_attention = nn.Linear(32,2)
        self.output = nn.Sequential(nn.LayerNorm(132),nn.Linear(132,56),nn.SiLU(),nn.Linear(56,9))

    def forward(self,f,context,mask):
        z = self.features(torch.cat((f,(f-f[:,:1]).clamp(-8.,8.)), -1))
        keep = mask[:,None,:,None]
        mean = (z*keep).sum(2)/keep.sum(2).clamp_min(1)
        peak = z.masked_fill(~keep,-20.).amax(2)
        peak = torch.where(mask.any(1)[:,None,None],peak,torch.zeros_like(peak))
        prob = self.window_attention(z).masked_fill(~keep,-1e4).softmax(2)*keep
        attn = torch.einsum("bowa,bowd->boad",prob,z).flatten(2)
        x = torch.cat((mean,peak,attn,context[:,None].expand(-1,f.shape[1],-1)), -1)
        return self.output(x).unflatten(2,(3,3))


def effects(hit, margin, option_count=len(OPTIONS)):
    correct = hit.unflatten(1,(option_count,3)).to(torch.int8)
    m = margin.unflatten(1,(option_count,3))
    # First comparison is against direct A. The other two are removal of DURA and removal of gain.
    j,d,g = correct.unbind(2)
    actual = torch.stack((j-j[:,:1],j-g,j-d),-1)
    j,d,g = m.unbind(2)
    continuous = (torch.stack((j-j[:,:1],j-g,j-d),-1)/.16).asinh().clamp(-4.,4.)
    return actual,continuous


EVENT_WEIGHT=(4.,6.)


def merit(z,complement=False):
    good,bad = (z[...,:2]-z.new_tensor(EVENT_WEIGHT).log()).sigmoid().unbind(-1)
    e = good-1.65*bad+.055*z[...,2]
    base,dura,gain = e.unbind(2)
    if complement:
        base = base+.22*dura.minimum(gain)+.055*(dura+gain)
    return torch.cat((torch.zeros_like(base[:,:1]),base[:,1:]),1)


def fit_head(panes,side,threshold,*,option_count=len(OPTIONS),seed=SEED,steps=STEPS):
    f,context,s,a,_,hit,margin,*_ = (torch.cat(v) for v in zip(*panes,strict=True))
    actual,continuous = effects(hit,margin,option_count)
    possible = s.any(1)
    valid = possible.nonzero().flatten()
    in_scope = (possible & (a>threshold[-1])).nonzero().flatten()
    changed = (possible & (actual[...,0]!=0).any(1)).nonzero().flatten()
    ablation = (possible & (actual[...,1:]!=0).flatten(1).any(1)).nonzero().flatten()
    if not len(valid) or not len(in_scope):
        raise ValueError("No valid source training pairs for marginal ranking")
    print("PAWR_BRANCH_MARGINAL_TRAIN_EVENTS",side,len(valid),len(in_scope),len(changed),len(ablation),flush=True)
    models=nn.ModuleDict({key:MarginalHead(f.shape[-1]) for key in ("rank","marginal")}).cuda()
    for key,model in models.items():
        complement=key=="marginal"
        optimizer=torch.optim.AdamW(model.parameters(),lr=.00037,weight_decay=.015)
        rng=torch.Generator().manual_seed(seed)
        sample=lambda x,n:x[torch.randint(len(x),(n,),generator=rng)]
        for step in range(1,steps+1):
            base=torch.cat((sample(valid,40),sample(in_scope,38)))
            tails=tuple(sample(x,16) for x in (changed,ablation) if len(x))
            idx=torch.cat((base,*tails))
            z=model(f[idx].cuda().float(),context[idx].cuda(),s[idx].cuda())
            reality=actual[idx].cuda()
            labels=torch.stack((reality>0,reality<0),-1).float()
            loss_events=F.binary_cross_entropy_with_logits(z[:len(base),...,:2],labels[:len(base)],
                                                          pos_weight=z.new_tensor(EVENT_WEIGHT),reduction="none")
            coeff=z.new_tensor((1.,.73,.73)) if complement else z.new_tensor((1.,.22,.22))
            classification=(loss_events.mean((0,1,3))*coeff).sum()
            m=F.smooth_l1_loss(z[...,2],continuous[idx].cuda(),reduction="none",beta=.20)
            regression=(m.mean((0,1))*coeff).sum()
            score=merit(z,complement=complement)
            outcome=reality[...,0].float()
            if complement:
                # The branch endpoints are compared with the actual joint prediction at the same dose.
                outcome=outcome+.24*reality[...,1:].amin(-1).float()
            ordered=outcome[:,:,None]>outcome[:,None,:]
            ranking=(F.softplus(.055+score[:,None,:]-score[:,:,None])*ordered).sum()/ordered.sum().clamp_min(1)
            loss=classification+.52*regression+.40*ranking
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            if step in (1,700,1400,steps):
                if not bool(loss.isfinite()):
                    raise ValueError("Nonfinite same-dose contrastive loss")
                print("PAWR_BRANCH_MARGINAL_FIT",side,key,step,float(loss.detach()),flush=True)
    return models.eval().requires_grad_(False)


@torch.no_grad()
def collect(project,side,modules,state,paired,reader,bank,rows,batch,threshold,role):
    clean=bank["clean"][rows.tolist()]
    pseudo=torch.cat([reader(x.cuda()).argmax(1) for x in clean.split(batch)])
    hold=role=="hold"
    if hold:
        pa,amp,dose,limit=q.compact.teacher(project,side)
    result=[]
    for view, signals in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        if role=="fit" and not view:
            continue
        blocks=[]
        for i in range(0,len(rows),batch):
            y=signals[i:i+batch].cuda()
            refs,waves,controls,f,context,s,a,cl=observe(y,modules,state,paired,threshold)
            iq=waves.flatten(1,2)
            if hold:
                native_out=refs[:,2 if side=="wisig" else 3]
                frozen=q.compact.forward(pa,amp,dose,limit,y)
                iq=torch.cat((iq,torch.stack((y,refs[:,1],native_out,frozen),1),controls),1)
            logits=q.study.classified(reader,iq,batch,q.dual.identity.CLASSES_PER_SIDE[side])
            expected=pseudo[i:i+len(y)]
            hit=logits.argmax(2)==expected[:,None]
            margin=q.cg.fusion.stage.target_margin(logits[:,:3*len(OPTIONS)],expected)
            if not bool(margin.isfinite().all() and f.isfinite().all() and context.isfinite().all()):
                raise ValueError("Nonfinite held or legal source packet evidence")
            blocks.append(tuple(v.cpu() for v in (f,context,s,a,cl,hit,margin)))
        result.append(tuple(torch.cat(v) for v in zip(*blocks,strict=True)))
        print("PAWR_BRANCH_MARGINAL_CACHE",side,role,view,len(rows),flush=True)
    return result


@torch.no_grad()
def predict(models,pane,batch):
    f,context,s,*_=pane
    return tuple(torch.cat([merit(model(x.cuda().float(),g.cuda(),m.cuda()),complement=(key=="marginal")).cpu()
                            for x,g,m in zip(f.split(batch),context.split(batch),s.split(batch),strict=True)])
                 for key,model in models.items())


def calibrate(models,panes,batch,threshold):
    results=[]
    for pane in panes[1:]:
        _,second=predict(models,pane,batch)
        raw,choice=second[:,1:].max(1)
        _,_,s,a,_,hit,*_=pane
        true=hit.unflatten(1,(len(OPTIONS),3))[:,:,0].int()
        keep=s.any(1)&(a>threshold[-1])
        result=true[torch.arange(len(keep)),choice+1]-true[:,0]
        results.append((raw[keep],result[keep]))
    value,gain=(torch.cat(v) for v in zip(*results,strict=True))
    if not len(value) or not bool(value.isfinite().all()):
        raise ValueError("Empty independent gate calibration split")
    cuts=torch.cat((value.quantile(torch.tensor([.25,.50,.75,.90])).clamp_min(0),
                    value.new_tensor((0.,float(value.max())+.0001)).clamp_min(0))).unique(sorted=True)
    entries=[]
    for level in cuts:
        use=value>level
        good=int((use&(gain>0)).sum())
        bad=int((use&(gain<0)).sum())
        entries.append(((good-1.65*bad,-bad,int(use.sum())),
                        dict(cut=float(level),wins=good,harms=bad,changes=int(use.sum()),eligible=len(value))))
    return max(entries,key=lambda x:x[0])[1]


def quarter(score,write):
    level,action=score[:,1:].max(1)
    indices=write.nonzero().flatten()
    order=level[indices].argsort(descending=True,stable=True)
    selected=indices[order[:len(indices)//4]]
    result=torch.zeros_like(action)
    result[selected]=action[selected]+1
    return result


def summarize(pane, scores, cal, threshold, clean_cut):
    _,_,s,a,cl,hit,_=pane
    end=3*len(OPTIONS)
    both,dura,gain=hit[:,:end].unflatten(1,(len(OPTIONS),3)).unbind(2)
    raw,ref,native_hit,pawr=hit[:,end:end+4].T
    controls=hit[:,end+4:]
    support=s.any(1)
    everyone=torch.ones_like(support)
    compare=q.ratio.residual.fixed.robust.compare
    fallback=torch.where(cl>=clean_cut,raw,ref)
    ids=torch.arange(len(s))
    direct=both[:,0]
    first,second=scores
    level,best=second[:,1:].max(1)
    guarded=torch.where(level>cal["cut"],best+1,0)
    existing=both[:,:3].any(1)
    novel=both[:,3:].any(1)&~existing
    found=~direct&both.any(1)
    result=dict(rows=len(s),native=int(native_hit.sum()),pawr=int(pawr.sum()),ref=int(ref.sum()),
                support=int(support.sum()),windows=int(s.sum()),coverage={})
    for i,rate in enumerate(RATES):
        result["coverage"][str(rate)]=page={}
        for mode,write in (("fixed",support&(a>threshold[i])),("matched",q.stage.ranked_write(support,a,rate))):
            detail=page[mode]=dict(writes=int(write.sum()),potential=int((write&found).sum()),
                novel=int((write&~ref&novel).sum()),options={},replacements={})
            actions=tuple(torch.full_like(ids,j) for j in range(len(OPTIONS)))+(
                first.argmax(1),second.argmax(1),guarded,quarter(first,write),quarter(second,write))
            for name,ix in zip((*OPTIONS,*POLICIES),actions,strict=True):
                selected=both[ids,ix]
                fixed=torch.where(write,selected,fallback)
                detail["options"][name]=dict(vs_native=compare(fixed,native_hit,everyone),
                    vs_pawr=compare(fixed,pawr,everyone),vs_direct=compare(selected,direct,write),
                    vs_dura=compare(selected,dura[ids,ix],write),vs_gain=compare(selected,gain[ids,ix],write),
                    missed=int((write&found&~selected).sum()),selected=torch.bincount(ix[write],minlength=len(OPTIONS)).tolist())
            best_hit=both[ids,best+1]
            detail["veto"]=[int((write&(guarded==0)&~direct&best_hit).sum()),
                            int((write&(guarded==0)&direct&~best_hit).sum())]
            for j,name in enumerate(("refined","bounded_refined")):
                fresh=both[:,OPTIONS.index(name)]
                detail["replacements"][name]=dict(both=compare(fresh,direct,write),
                    dura=compare(fresh,controls[:,2*j],write),gain=compare(fresh,controls[:,2*j+1],write))
    return result


def source_roles(project,side,*,seed=SEED,extra_exclusions=(),full_branch_fit=False):
    exclude=tuple(((450,450),s) for s in (mix.local.SEED,mix.SEED,route.SEED,component.SEED,turn.SEED,
                                        endpoint.geo.SEED,endpoint.SEED,utility.SEED))
    bank,fit,tune,held,panels=native.partition_roles(project,side,hold_seed=seed,additional_exclusions=exclude+extra_exclusions)
    cg=q.cg
    preceding=((cg.cross.SIZES,cg.cross.SEED),(cg.fusion.SIZES,cg.fusion.SEED),(cg.profile.SIZES,cg.profile.SEED))
    extra,(fit_a,)=q.ratio.adoption.source(project,side,sizes=cg.SIZES,seed=cg.SEED,exclude_adoption=True,
                                           exclude_partitions=preceding,selected_roles=(0,))
    order=fit[np.random.default_rng(native.SEED).permutation(len(fit))]
    extra_ids=set(extra["physical_u_rows"][fit_a].tolist())
    core_ids=set(bank["physical_u_rows"][np.concatenate((fit,tune))].tolist())
    held_ids=set(held["physical_u_rows"][np.concatenate(panels)].tolist())
    if len(fit_a)!=1200 or len(order)!=1800 or len(tune)!=360 or extra_ids&(core_ids|held_ids) or core_ids&held_ids:
        raise ValueError("Unexpected or overlapping branch, gate, calibration and held physical packets")
    joint={key:torch.cat((bank[key],extra[key])) if torch.is_tensor(bank[key]) else np.concatenate((bank[key],extra[key]))
           for key in ("clean","physical_u_rows","source_group_rows")}
    if full_branch_fit:
        return bank, order, joint, len(bank["clean"])+fit_a, tune, held, panels
    gate=np.concatenate((order[1500:],len(bank["clean"])+fit_a))
    return bank, order[:900], joint, gate, tune, held, panels


def run(project,side,out,batch):
    start=time.perf_counter()
    paths,selector=q.prior.source_parent(project,side)
    reader=q.dual.identity.reader(project,side)
    q.study.smoke(paths,selector,reader,side)
    state=(paths,selector,q.ratio.adoption.load_rank(project,side),q.ratio.residual.fixed.robust.frozen_raw(project,side),
           q.ratio.load_paths(project,side),q.m.frozen_gates(project,side),q.cg.cross.previous.cutoff(project,side))
    reference,paired,threshold,clean_cut=route.parent_models(project,side)
    parent=endpoint.load_parent(project,side,threshold,clean_cut)
    torch.manual_seed(SEED)
    fresh=refinement(parent)
    modules=(reference,parent,fresh)
    choose_ref=partial(endpoint.common_reference,paths=paths,selector=selector)
    with torch.no_grad():
        y=torch.randn(2,256 if side=="wisig" else 8192,device="cuda",dtype=torch.complex64)
        refs,waves,controls,f,context,s,*_=observe(y,modules,state,paired,threshold)
        torch.testing.assert_close(choose_ref(y),refs[:,1],rtol=3e-5,atol=3e-6)
        torch.testing.assert_close(waves[:,0],waves[:,7],rtol=3e-5,atol=3e-6)
        z=MarginalHead().cuda()(f.float(),context,s)
        if controls.shape!=(2,4,y.shape[-1]) or z.shape!=(2,len(OPTIONS),3,3) or not bool(z.isfinite().all()):
            raise ValueError("Unexpected matched marginal smoke shapes")
    print("PAWR_BRANCH_MARGINAL_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    bank,branch,joined,fit,tune,held,panels=source_roles(project,side)
    cache=native.fit_cache(project,side,paths,bank,branch,batch,reference=choose_ref)
    changes=native.train(paths,fresh,cache,side,objective=partial(endpoint.transport_loss,method="direct"),
                          steps=BRANCH_STEPS,seed=SEED,lr=.00025,uses_reference=True)
    fresh.eval().requires_grad_(False)
    del cache
    model=fit_head(collect(project,side,modules,state,paired,reader,joined,fit,batch,threshold,"fit"),side,threshold)
    cal=calibrate(model,collect(project,side,modules,state,paired,reader,bank,tune,batch,threshold,"cal"),batch,threshold)
    q.compact.save(out/"branch-marginal.pt",dict(side=side,parent=endpoint.PARENT,dose=DOSE,options=OPTIONS,
        adapter=fresh.state_dict(),model=model.state_dict(),calibration=cal,threshold=threshold,clean_cut=clean_cut))
    results=[]
    for idx in panels:
        p=collect(project,side,modules,state,paired,reader,held,idx,batch,threshold,"hold")
        results.append([summarize(block,predict(model,block,batch),cal,threshold,clean_cut) for block in p])
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,dose=DOSE,branch_fit=len(branch),gate_fit=len(fit),
        tune=len(tune),hold=[len(i) for i in panels],options=OPTIONS,readouts=(*OPTIONS,*POLICIES),
        traces=changes,calibration=cal,panels=results,elapsed_seconds=time.perf_counter()-start,
        claim="Only own-side source U, own clean pseudo labels for the decision networks, historical LoRa replay."))
    print("PAWR_BRANCH_MARGINAL_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    out=args.run/args.side
    if (out/"branch-marginal.pt").exists() or (out/"source-u.json").exists():
        raise FileExistsError("Matched branch marginal output already exists")
    run(args.project,args.side,out,24 if args.side=="wisig" else 8)
