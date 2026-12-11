"""Probe same-dose fusion of independently computed recovery-stage changes."""

import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_marginal_fusion as m


ratio, cg, eq, study, prior, compact, dual = m.ratio, m.cg, m.eq, m.study, m.prior, m.compact, m.dual
SEED, DOSE = 2026121673, m.DOSE
RATES = (.05,.20,.50)
FAMILIES = ("aligned_late", "relative_late", "dura_early", "gain_early", "relative_early")
ACTIONS = ("dura","gain","average","residual_split","phase_amplitude","amplitude_phase")
BASE = ("reference","native","fixed_pawr","previous","legacy","physical_split","guided_half")
GATES = ("legacy","opportunity","clean_opportunity")
N_OLD = m.N
N_FAMILY = len(FAMILIES)
N_ACTION = len(ACTIONS)


def source_hold(project, side):
    if side == "lora":
        bank,(*_,first,second) = ratio.residual.source_roles(project,side,reuse_source_fit=True)
        return bank,(first,second)
    sym = ratio.residual.symmetric
    s = m.previous.spatial
    earlier = ((cg.cross.SIZES,cg.cross.SEED),(cg.fusion.SIZES,cg.fusion.SEED),
               (cg.profile.SIZES,cg.profile.SEED),(cg.SIZES,cg.SEED))
    reserved = earlier + ((sym.opportunity.SIZES,sym.opportunity.SEED),(sym.SIZES,sym.SEED),
                          (ratio.residual.SIZES,ratio.residual.SEED),((450,450),ratio.SEED),
                          ((450,450),s.SEED),((450,450),m.previous.SEED),((450,450),m.SEED))
    return ratio.adoption.source(project,side,sizes=(450,450),seed=SEED,
                                 exclude_adoption=True,exclude_partitions=reserved)


def relative_stage(ref, before, after, width, level):
    floor = .045*level[:,None]
    k = ((after.abs()+floor)/(before.abs()+floor)).log().clamp(-.70,.70)
    cross = after * before.conj()
    theta = cross.angle().clamp(-.8,.8)
    evidence = (torch.minimum(before.abs(),after.abs())/(3.*floor)).clamp(0.,1.)
    return (ref*torch.expm1(torch.complex(k,theta)*evidence)).unflatten(-1,(-1,width))


def normalize(delta, scale):
    return eq.unit_direction(delta) * scale[:,None,:,None]


def feasible(delta, shifts, ref, scale):
    return ((eq.power(delta).sqrt()>1e-5*scale[:,None])
            & (shifts.abs()<=eq.AMP_CAP*ref[:,None].abs()+1e-8).all(-1)).all(1)


def complement(d, g, phase):
    da,dp = m.projected(d,phase)
    ga,gp = m.projected(g,phase)
    independent = (torch.stack((da,dp,ga,gp),1).abs().square().mean(-1)>1e-6).all(1)
    return (independent,eq.unit_direction(dp)+eq.unit_direction(ga),
            eq.unit_direction(da)+eq.unit_direction(gp))


@torch.no_grad()
def proposals(y,end,mid,ref,previous,support):
    width = y.shape[-1]//support.shape[-1]
    x = ref.unflatten(-1,(-1,width))
    scale = DOSE*eq.power(y.unflatten(-1,(-1,width))).sqrt()
    level = eq.power(y).sqrt().clamp_min(1e-7)
    phase = x/x.abs().clamp_min(1e-7)
    transport = ratio.residual.symmetric
    aligned = [transport.aligned_innovation(ref,mid[:,k],end[:,k]-mid[:,k],width)[0] for k in (0,1)]
    late = [relative_stage(ref,mid[:,k],end[:,k],width,level) for k in (0,1)]
    early = [relative_stage(ref,y,mid[:,k],width,level) for k in (0,1)]
    pairs = (aligned,late,(early[0],late[1]),(late[0],early[1]),early)
    h,error,_ = cg.cross.crossfit(y,ref,width)
    floor = (1e-5*scale).clamp_min(1e-10)
    basis = torch.stack([torch.stack(p,1) for p in pairs],1)
    unit = eq.unit_direction(basis)
    observed = (cg.cross.delays(unit.flatten(1,2).flatten(-2))*h[:,None]).sum(-1)
    observed = observed.unflatten(1,(N_FAMILY,2)).unflatten(-1,(-1,width))
    residual = error.unflatten(-1,(-1,width))
    response = (observed.conj()*residual[:,None,None]).real.mean(-1)
    matched = relative_mask(response[:,:,0]-response[:,:,1],support)
    previous_delta = (previous-ref[:,None]).unflatten(-1,(-1,width))
    fallback = previous_delta[:,(1,2,3,11,3,3)]
    menus,valid = [],[]
    for k in range(N_FAMILY):
        d,g = unit[:,k].unbind(1)
        independent,dp_ga,da_gp = complement(d,g,phase)
        candidate = torch.stack((d,g,.5*(d+g),torch.where(matched[:,k,:,None],d,g),dp_ga,da_gp),1)
        shifts = normalize(candidate,scale)
        active = support & independent & (eq.power(basis[:,k]).sqrt()>floor[:,None]).all(1)
        active &= feasible(candidate,shifts,x,scale)
        edit = torch.where(active[:,None,:,None],shifts,fallback)
        sampled = (x[:,None]+edit).flatten(-2)
        actual = eq.power((sampled-ref[:,None]).unflatten(-1,(-1,width))).sqrt()
        error_rms = (actual-scale[:,None]*support[:,None]).abs()/level[:,None,None]
        if not bool(sampled.isfinite().all()) or error_rms.amax()>1e-6:
            raise ValueError("Stage transport changed the physical window or write dose")
        valid.append(active)
        menus.append(sampled)
    return torch.cat(menus,1),torch.stack(valid,1)


def relative_mask(merit,support):
    order = merit.masked_fill(~support[:,None],-torch.inf).argsort(descending=True,stable=True).argsort(-1)
    return order < support.sum(-1)[:,None,None]//2


def ranked_write(available,score,rate):
    rows = torch.where(available)[0]
    ranked = rows[score[rows].argsort(descending=True,stable=True)]
    chosen = torch.zeros_like(available)
    chosen[ranked[:round(rate*len(available))]] = True
    return chosen


def summarize(pane, threshold):
    h,s,valid,gate = pane
    ref,native,fixed,previous,legacy,split,half = h[:,:len(BASE)].T
    v = h[:,len(BASE):len(BASE)+N_FAMILY*N_ACTION].unflatten(1,(N_FAMILY,N_ACTION))
    old = h[:,len(BASE)+N_FAMILY*N_ACTION:]
    supported = s.any(1)
    some_stage = valid.any(2)
    wrong = ~ref&supported
    earlier = old.any(1)
    better = (v[:,:,2:].any(2)&some_stage)
    single = (v[:,:,:2].any(2)&some_stage).any(1)
    novel = wrong&~earlier&~single&better.any(1)
    cmp = ratio.residual.fixed.robust.compare
    all_rows = torch.ones_like(wrong)
    record = dict(rows=len(h),support=int(supported.sum()),ref=int(ref.sum()),native=int(native.sum()),
        fixed=int(fixed.sum()),previous=int(previous.sum()),windows=int(s.sum()),stage_windows=valid.sum((0,2)).tolist(),
        old_oracle=int((wrong&earlier).sum()),plus_single_oracle=int((wrong&(earlier|single)).sum()),
        plus_stage_oracle=int((wrong&(earlier|single|better.any(1))).sum()),new_joint_only=int(novel.sum()),
        exclusive_by_action=((wrong&~earlier&~single)[:,None,None]&v[:,:,2:]&some_stage[:,:,None]).sum(0).tolist(),
        rates={})
    for i,rate in enumerate(RATES):
        page = record["rates"][str(rate)] = {}
        for t,gate_name in enumerate(GATES):
            scored = gate[:,t]
            cfg = page[gate_name] = {}
            pairs = (("matched",ranked_write(supported,scored,rate)),
                     ("fixed",supported&(scored>threshold[i,t])))
            for mode,write in pairs:
                outputs = cfg[mode] = {}
                def result(chosen):
                    final = torch.where(write,chosen,ref)
                    return dict(writes=int(write.sum()),vs_ref=cmp(chosen,ref,write),
                        vs_native=cmp(final,native,all_rows),vs_pawr=cmp(final,fixed,all_rows),
                        vs_previous=cmp(final,previous,all_rows))
                for name,hit in zip(BASE[-3:],(legacy,split,half),strict=True):
                    outputs[name] = result(hit)
                for family,label in enumerate(FAMILIES):
                    exposure = write&some_stage[:,family]
                    for j,name in enumerate(ACTIONS[2:],start=2):
                        chosen = v[:,family,j]
                        outputs[f"{label}_{name}"] = result(chosen)|dict(
                            stage_writes=int(exposure.sum()),vs_dura=cmp(chosen,v[:,family,0],write),
                            vs_gain=cmp(chosen,v[:,family,1],write),new_joint=int((novel&exposure&chosen).sum()))
    return record


@torch.no_grad()
def cache(project,side,state,reader,bank,rows,batch,threshold):
    y0 = bank["clean"][rows.tolist()]
    labels = torch.cat([reader(x.cuda()) for x in y0.split(batch)]).argmax(1)
    pa,amp,dose,limit = compact.teacher(project,side)
    paths = state[0]
    cutoff = cg.cross.previous.cutoff(project,side)
    out = []
    for view,packets in enumerate(prior.prev.source_views(project,side,bank,rows)):
        pieces = []
        for i in range(0,len(packets),batch):
            y = packets[i:i+batch].cuda()
            end,mid = paths(y)
            reusable = (lambda unused: (end,mid),*state[1:])
            _,ref,old,oracle,prev,_,_,supp,adopt,_,_ = m.observe(y,*reusable,cutoff)
            stage,valid = proposals(y,end,mid,ref,old,supp)
            native = end[:,0 if side=="wisig" else 1]
            fixed = compact.forward(pa,amp,dose,limit,y)
            first = torch.stack((ref,native,fixed,prev,old[:,0],old[:,11],old[:,6]),1)
            waves = torch.cat((first,stage,old,oracle),1)
            logits = study.classified(reader,waves,batch,dual.identity.CLASSES_PER_SIDE[side])
            hit = logits.argmax(2)==labels[i:i+len(y),None]
            pieces.append(tuple(v.cpu() for v in (hit,supp,valid,adopt)))
        record = summarize(tuple(torch.cat(v) for v in zip(*pieces,strict=True)),threshold)
        out.append(record)
        print("PAWR_STAGE_TRANSPORT_HELD",side,view,len(y0),record["old_oracle"],record["plus_stage_oracle"],flush=True)
    return out


@torch.no_grad()
def run(project,side,out,batch):
    start = time.perf_counter()
    paths,parent = prior.source_parent(project,side)
    reader = dual.identity.reader(project,side)
    study.smoke(paths,parent,reader,side)
    state = (paths,parent,ratio.adoption.load_rank(project,side),
             ratio.residual.fixed.robust.frozen_raw(project,side),ratio.load_paths(project,side),m.frozen_gates(project,side))
    cutoff = cg.cross.previous.cutoff(project,side)
    torch.manual_seed(SEED)
    y = torch.randn(2,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
    end,mid = paths(y)
    fixed_path = (lambda unused: (end,mid),*state[1:])
    _,ref,old,_,_,_,_,s,score,_,_ = m.observe(y,*fixed_path,cutoff)
    wave,valid = proposals(y,end,mid,ref,old,s)
    if wave.shape!=(len(y),N_FAMILY*N_ACTION,y.shape[-1]) or valid.shape!=(len(y),N_FAMILY,s.shape[-1]):
        raise ValueError("Unexpected stage proposals on real checkpoint")
    model = torch.load(project/"runs"/"20261211-phase1-pawr-marginal-fusion-lora-wisig-s2026121663-r01"/side/
                       "marginal-fusion.pt",map_location="cpu",weights_only=True)
    if model["side"]!=side or tuple(model["gates"])!=GATES or tuple(model["actions"])!=m.NAMES or model["dose"]!=DOSE:
        raise ValueError("Expected original same-side IQ calibration")
    threshold = model["threshold"]
    if threshold.shape!=(len(RATES),len(GATES)) or not bool(threshold.isfinite().all() and score.isfinite().all()):
        raise ValueError("Invalid frozen IQ calibration")
    print("PAWR_STAGE_TRANSPORT_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    bank,panels = source_hold(project,side)
    result = [cache(project,side,state,reader,bank,r,batch,threshold) for r in panels]
    dual.bench.write_json(out/"source-u.json",dict(side=side,hold=[len(r) for r in panels],dose=DOSE,
        families=FAMILIES,actions=ACTIONS,gates=GATES,fresh_hold=side=="wisig",panels=result,
        elapsed_seconds=time.perf_counter()-start,claim="Frozen source U candidate falsification. LoRa repeats 1613 holds."))
    print("PAWR_STAGE_TRANSPORT_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("root",type=Path)
    parser.add_argument("--batch",type=int,default=12)
    args=parser.parse_args()
    run(args.project,args.side,args.root/args.side,args.batch)
