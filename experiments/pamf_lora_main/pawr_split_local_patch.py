"""Learn the identity effect of changing only a local part of a same-dose fusion."""

import argparse
from copy import deepcopy
from functools import partial
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_anchored_turn as turn
from . import pawr_split_branch_marginal as marginal


endpoint,utility,component,q,native = marginal.endpoint,marginal.utility,turn.component,turn.q,turn.native
route,mix = turn.route,turn.mix
DOSE,RATES = turn.DOSE,turn.RATES
SEED,BRANCH_STEPS,STEPS = 2026121823,600,2350
REGIONS = 4
GLOBALS = ("direct_a","split","paired","refined")
OPTIONS = (*GLOBALS,*(f"split_{i+1}" for i in range(REGIONS)),*(f"refined_{i+1}" for i in range(REGIONS)))
POLICIES = ("global_local","patch_rank","patch_marginal","patch_guarded","rank_quarter","marginal_quarter","two_patches")
UPGRADES = ("refined", *(f"refined_{i+1}" for i in range(REGIONS)))


class PatchEdit(nn.Module):
    """Learn near and wider modifications inside the original CG or gain stage."""

    def __init__(self,parent,inputs,outputs,spectral):
        super().__init__()
        self.parent=parent.eval().requires_grad_(False)
        mode="circular" if spectral else "zeros"
        self.seed=nn.Conv1d(inputs,20,1)
        self.local=nn.Conv1d(20,20,5,padding=2,padding_mode=mode,groups=20)
        self.context=nn.Conv1d(20,20,5,dilation=4,padding=8,padding_mode=mode,groups=20)
        self.update=nn.Conv1d(60,outputs,1)
        nn.init.zeros_(self.update.weight)
        nn.init.zeros_(self.update.bias)

    def forward(self,x):
        seed=F.silu(self.seed(x))
        local=F.silu(self.local(seed))
        context=F.silu(self.context(seed))
        residual=self.update(torch.cat((seed,local,context),1)).tanh()
        stability=(-.7*(local-context).square().mean(1,keepdim=True)).exp()
        return self.parent(x)+.26*stability*residual


def refit(parent):
    dims=dict(dura_early=(11,2,False),dura_late=(11,3,False),
              gain_early=(8,1,True),gain_late=(8,2,True))
    return nn.ModuleDict({k:PatchEdit(deepcopy(parent[k]),*cfg) for k,cfg in dims.items()}).cuda()


def local_objective(y,first,final,target,base_first,base_final,clean,*,early,side,reference):
    core=endpoint.transport_loss(y,first,final,target,base_first,base_final,clean,
                                 early=early,side=side,reference=reference,method="direct")
    width=32 if side=="wisig" else 128
    y,first,final,target,base_first,base_final,reference=(x.reshape(len(y),-1)
        for x in (y,first,final,target,base_first,base_final,reference))
    desired,quality=mix.local.align_pair(target,reference,width)
    level=q.eq.power(y.unflatten(-1,(-1,width))).clamp_min(1e-8).sqrt()
    current=reference.unflatten(-1,(-1,width))
    need=(desired-current)/level[...,None]
    magnitude=q.eq.power(need)
    gaps=magnitude.masked_fill(quality<.38,-1.)
    focus=torch.zeros_like(gaps,dtype=torch.bool)
    focus.scatter_(1,gaps.topk(max(1,gaps.shape[1]//REGIONS),dim=1).indices,True)
    reliable=(~clean[:,None])*focus*(quality-.38).clamp(0.,.62)
    direction=((first-base_first) if early else (final-base_final)).unflatten(-1,(-1,width))
    unit=component.local_unit(direction/level[...,None],.018)
    utility=2.*mix.correlations(unit,need)-DOSE*q.eq.power(unit)
    return .65*core+.35*(F.softplus(-3.*utility.clamp(-2.,2.))*reliable).sum()/reliable.sum().clamp_min(1.)


def quarters(windows,device):
    return torch.arange(windows,device=device)[None]*REGIONS//windows==torch.arange(REGIONS,device=device)[:,None]


def replace_local(direct,new,regions):
    return torch.where(regions[None,:,None,:,None],new[:,None],direct[:,None])


@torch.no_grad()
def observe(y,modules,state,paired,threshold):
    refs,split,continuous,(axes,*_),support,a,cl=utility.unfold_input(y,modules,state,paired)
    direct=utility.assemble(axes,(0,1))
    fresh=utility.assemble(axes,(2,3))
    ref=refs[:,1]
    windows=axes.shape[1]
    regions=quarters(windows,y.device)
    old_patch=replace_local(direct,split,regions)
    new_patch=replace_local(direct,fresh,regions)
    proposals=torch.cat((torch.stack((direct,split,continuous,fresh),1),old_patch,new_patch),1)
    dura_old,gain_old=turn.component_controls(direct,fresh)
    controls=torch.stack((dura_old,gain_old),1)
    old_direction=direct[:,:1]
    local_controls=replace_local(old_direction,controls,regions).flatten(1,2)
    variants=torch.cat((controls,local_controls),1)
    duplicates=variants[:,:,None].expand(-1,-1,3,-1,-1)
    wave,support,_=component.render(y,ref,torch.cat((proposals,duplicates),1),support)
    candidates=wave[:,:len(OPTIONS)]
    f,context=marginal.iq_features(y,ref,candidates,support,a,cl,threshold,axes.shape[-1])
    tags=torch.cat((torch.zeros_like(regions[:1]),torch.ones_like(regions[:3]),regions,regions),0)
    local=candidates[:,:,0]-candidates[:,:1,0]
    size=q.eq.power(local.unflatten(-1,(-1,axes.shape[-1]))).sqrt()
    signal=q.eq.power(y.unflatten(-1,(-1,axes.shape[-1]))).clamp_min(1e-8).sqrt()
    source_pos=torch.linspace(-1,1,windows,device=y.device)
    features=torch.stack((tags[None].expand(len(y),-1,-1).float(),(size/(DOSE*signal[:,None])).clamp(0,5),
                          source_pos[None,None].expand(len(y),len(OPTIONS),-1)),-1)
    return refs,candidates,wave[:,len(OPTIONS):,0],torch.cat((f,features.half()),-1),context,support,a,cl


def policy_meta(second,cut):
    level,idx=second[:,len(GLOBALS):].max(1)
    return level,idx+len(GLOBALS),torch.where(level>cut,idx+len(GLOBALS),0)


def feasible_scores(scores,features,support):
    eligible=((features[...,-2]>.001)&support[:,None]).any(2)
    eligible[:,0]=True
    return scores.masked_fill(~eligible,-torch.inf)


def quarter(scores,write):
    values,idx,_=policy_meta(scores,0.)
    eligible=(write&values.isfinite()).nonzero().flatten()
    ranking=values[eligible].argsort(descending=True,stable=True)
    selection=eligible[ranking[:int(write.sum())//4]]
    result=torch.zeros_like(idx)
    result[selection]=idx[selection]
    return result


def select_two(scores,cut,wave):
    value=scores[:,len(GLOBALS):]
    win,idx=value.max(1)
    first=idx%REGIONS
    others=torch.arange(2*REGIONS,device=value.device)%REGIONS
    win2,idx2=value.masked_fill(first[:,None]==others[None],-torch.inf).max(1)
    use=(win>cut)&(win2>cut)
    active1=win>cut
    a,b=idx+len(GLOBALS),idx2+len(GLOBALS)
    rows=torch.arange(len(wave),device=wave.device)
    length=wave.shape[-1]
    # The two patches use disjoint quarters and share the same raw window-dose mask.
    mask=quarters(length,wave.device)
    choose_first=active1[:,None]&mask[first]
    choose_second=use[:,None]&mask[idx2%REGIONS]
    merged=torch.where(choose_first[:,None],wave[rows,a],wave[:,0])
    merged=torch.where(choose_second[:,None],wave[rows,b],merged)
    return merged,torch.stack((active1,use),-1)


def calibration(models,panes,batch,threshold):
    cells=[]
    for s in panes[1:]:
        _,scores=marginal.predict(models,s,batch)
        features,_,mask,a,_,hit,_=s
        value,k,_=policy_meta(feasible_scores(scores,features,mask),0.)
        keep=mask.any(1)&(a>threshold[-1])&value.isfinite()
        good=hit.unflatten(1,(len(OPTIONS),3))[:,:,0].int()
        effect=good[torch.arange(len(a)),k]-good[:,0]
        cells.append((value[keep],effect[keep]))
    value,effect=(torch.cat(v) for v in zip(*cells,strict=True))
    if not len(value) or not bool(value.isfinite().all()):
        raise ValueError("No supported patch calibration observations")
    cuts=torch.cat((value.quantile(torch.tensor([.25,.50,.75,.90])).clamp_min(0.),
                    value.new_tensor((0.,float(value.max())+1e-4)).clamp_min(0.))).unique(sorted=True)
    result=[]
    for cut in cuts:
        choose=value>cut
        gain=int((choose&(effect>0)).sum())
        harm=int((choose&(effect<0)).sum())
        result.append(((gain-1.62*harm,-harm,int(choose.sum())),dict(cut=float(cut),gains=gain,harms=harm,
                      switches=int(choose.sum()),eligible=len(choose))))
    return max(result,key=lambda row:row[0])[1]


@torch.no_grad()
def collect(project,side,modules,state,paired,reader,bank,rows,batch,threshold,role,model=None,cal=None):
    clean=bank["clean"][rows.tolist()]
    pseudo=torch.cat([reader(x.cuda()).argmax(1) for x in clean.split(batch)])
    hold=role=="hold"
    if hold:
        pa,amp,dose,limit=q.compact.teacher(project,side)
    result=[]
    for view,signals in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        if role=="fit" and not view:
            continue
        blocks=[]
        for i in range(0,len(rows),batch):
            y=signals[i:i+batch].cuda()
            refs,waves,controls,f,ct,s,a,cl=observe(y,modules,state,paired,threshold)
            iq=waves.flatten(1,2)
            if hold:
                pred=marginal.merit(model["marginal"](f.float(),ct,s),complement=True)
                double,count=select_two(feasible_scores(pred,f,s),cal["cut"],waves)
                baseline=refs[:,2 if side=="wisig" else 3]
                fixed=q.compact.forward(pa,amp,dose,limit,y)
                iq=torch.cat((iq,double,torch.stack((y,refs[:,1],baseline,fixed),1),controls),1)
            score=q.study.classified(reader,iq,batch,q.dual.identity.CLASSES_PER_SIDE[side])
            label=pseudo[i:i+len(y)]
            hit=score.argmax(2)==label[:,None]
            margin=q.cg.fusion.stage.target_margin(score[:,:3*len(OPTIONS)],label)
            if not bool(margin.isfinite().all() and f.isfinite().all()):
                raise ValueError("Nonfinite paired patch features or margin")
            base=(f,ct,s,a,cl,hit,margin)
            if hold:
                base+= (count,)
            blocks.append(tuple(v.cpu() for v in base))
        result.append(tuple(torch.cat(v) for v in zip(*blocks,strict=True)))
        print("PAWR_LOCAL_PATCH_CACHE",side,role,view,len(rows),flush=True)
    return result


def summarize(pane,pred,cal,threshold,clean_cut):
    f,_,s,a,cl,hit,_,double_count=pane
    end=3*len(OPTIONS)
    both,dura,gain=hit[:,:end].unflatten(1,(len(OPTIONS),3)).unbind(2)
    multi,multi_d,multi_g=hit[:,end:end+3].T
    raw,ref,native_hit,pawr=hit[:,end+3:end+7].T
    controls=hit[:,end+7:]
    support=s.any(1)
    everyone=torch.ones_like(support)
    fallback=torch.where(cl>=clean_cut,raw,ref)
    compare=q.ratio.residual.fixed.robust.compare
    first,second=(feasible_scores(z,f,s) for z in pred)
    row=torch.arange(len(s))
    primary=both[:,0]
    old=both[:,:len(GLOBALS)].any(1)
    patch=both[:,len(GLOBALS):].any(1)
    first_value,first_idx,_=policy_meta(first,0.)
    second_value,second_idx,accepted=policy_meta(second,cal["cut"])
    raw_patch=torch.where(first_value>0,first_idx,0)
    dual_patch=torch.where(second_value>0,second_idx,0)
    out=dict(rows=len(s),native=int(native_hit.sum()),pawr=int(pawr.sum()),ref=int(ref.sum()),
             support=int(support.sum()),windows=int(s.sum()),coverage={})
    for i,rate in enumerate(RATES):
        out["coverage"][str(rate)]=r={}
        for mode,write in (("fixed",support&(a>threshold[i])),("matched",q.stage.ranked_write(support,a,rate))):
            potential=write&~primary&(old|patch)
            found=write&~primary&patch
            local_novel=write&~ref&patch&~old
            both_only=local_novel&~(dura.any(1)|gain.any(1)|controls.any(1))
            page=r[mode]=dict(writes=int(write.sum()),potential=int(potential.sum()),patch_potential=int(found.sum()),
                novel=int(local_novel.sum()),exclusive=int(both_only.sum()),options={},replacements={})
            gates=(first.argmax(1),raw_patch,dual_patch,accepted,
                   quarter(first,write),quarter(second,write))
            picks=tuple(torch.full_like(row,j) for j in range(len(OPTIONS)))+gates
            for name,idx in zip((*OPTIONS,*POLICIES[:-1]),picks,strict=True):
                outcome=both[row,idx]
                page["options"][name]=counts(outcome,dura[row,idx],gain[row,idx],idx>0,primary,fallback,
                    native_hit,pawr,write,everyone,potential,compare)
                page["options"][name]["choices"]=torch.bincount(idx[write],minlength=len(OPTIONS)).tolist()
            page["options"]["two_patches"]=counts(multi,multi_d,multi_g,double_count[:,0],primary,fallback,
                native_hit,pawr,write,everyone,potential,compare)
            page["options"]["two_patches"]["second"]=int((write&double_count[:,1]).sum())
            for n,k in enumerate(UPGRADES):
                fresh=both[:,OPTIONS.index(k)]
                parent=primary
                page["replacements"][k]=dict(both=compare(fresh,parent,write),
                    dura=compare(fresh,controls[:,2*n],write),gain=compare(fresh,controls[:,2*n+1],write))
    return out


def counts(selected,dura,gain,changed,direct,fallback,native_hit,pawr,write,everyone,potential,compare):
    final=torch.where(write,selected,fallback)
    return dict(vs_native=compare(final,native_hit,everyone),vs_pawr=compare(final,pawr,everyone),
        vs_direct=compare(selected,direct,write),vs_dura=compare(selected,dura,write),
        vs_gain=compare(selected,gain,write),switches=int((changed&write).sum()),missed=int((potential&~selected).sum()))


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
    new=refit(parent)
    modules=(reference,parent,new)
    choose_ref=partial(endpoint.common_reference,paths=paths,selector=selector)
    with torch.no_grad():
        y=torch.randn(2,256 if side=="wisig" else 8192,device="cuda",dtype=torch.complex64)
        refs,wave,controls,f,context,s,*_=observe(y,modules,state,paired,threshold)
        torch.testing.assert_close(choose_ref(y),refs[:,1],rtol=3e-5,atol=3e-6)
        torch.testing.assert_close(wave[:,0],wave[:,3],rtol=3e-5,atol=3e-6)
        test=marginal.MarginalHead(f.shape[-1]).cuda()(f.float(),context,s)
        combine,_=select_two(marginal.merit(test,complement=True),0.,wave)
        width=y.shape[-1]//s.shape[1]
        dose=q.eq.power((combine-refs[:,1:2]).unflatten(-1,(-1,width))).sqrt()
        expected=DOSE*q.eq.power(y.unflatten(-1,(-1,width))).sqrt()*s
        torch.testing.assert_close(dose,expected[:,None].expand_as(dose),rtol=.001,atol=1e-6)
        if controls.shape!=(2,2*len(UPGRADES),y.shape[-1]) or not bool(test.isfinite().all()):
            raise ValueError("Local patch real-checkpoint no-query smoke failed")
    print("PAWR_LOCAL_PATCH_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    bank,branch,joined,fit,tune,held,panels=marginal.source_roles(project,side,seed=SEED,
                                                               extra_exclusions=(((450,450),marginal.SEED),))
    cache=native.fit_cache(project,side,paths,bank,branch,batch,reference=choose_ref)
    changes=native.train(paths,new,cache,side,objective=local_objective,steps=BRANCH_STEPS,
                          seed=SEED,lr=.00024,uses_reference=True)
    new.eval().requires_grad_(False)
    del cache
    model=marginal.fit_head(collect(project,side,modules,state,paired,reader,joined,fit,batch,threshold,"fit"),
                            side,threshold,option_count=len(OPTIONS),seed=SEED,steps=STEPS)
    cal=calibration(model,collect(project,side,modules,state,paired,reader,bank,tune,batch,threshold,"cal"),batch,threshold)
    q.compact.save(out/"local-patch.pt",dict(side=side,parent=endpoint.PARENT,dose=DOSE,options=OPTIONS,
        adapter=new.state_dict(),model=model.state_dict(),calibration=cal,threshold=threshold,clean_cut=clean_cut))
    results=[]
    for idx in panels:
        panes=collect(project,side,modules,state,paired,reader,held,idx,batch,threshold,"hold",model,cal)
        results.append([summarize(p,marginal.predict(model,p[:7],batch),cal,threshold,clean_cut) for p in panes])
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,dose=DOSE,branch_fit=len(branch),gate_fit=len(fit),
        tune=len(tune),hold=[len(r) for r in panels],options=OPTIONS,readouts=(*OPTIONS,*POLICIES),
        traces=changes,calibration=cal,panels=results,elapsed_seconds=time.perf_counter()-start,
        claim="Own-side original frozen head on U clean pseudo labels. Only fit and replay U."))
    print("PAWR_LOCAL_PATCH_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("run",type=Path)
    a=p.parse_args()
    out=a.run/a.side
    if (out/"local-patch.pt").exists() or (out/"source-u.json").exists():
        raise FileExistsError("Local patch artifact already exists")
    run(a.project,a.side,out,24 if a.side=="wisig" else 12)
