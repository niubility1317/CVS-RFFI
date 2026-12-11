"""Fuse response and held-window donor directions on an equal-dose support."""

import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_crossfit_reference as cross


adoption, fixed, study, prior, compact, dual = cross.adoption, cross.fixed, cross.study, cross.prior, cross.compact, cross.dual
group, raw, oracle, eq, stage = cross.group, cross.raw, cross.oracle, cross.eq, cross.stage
SEED, STEPS = 2026121561, 2800
SIZES = (1800, 360, 450, 450)
RATES = (.05, .20, .50)
DOSE = fixed.DOSE
NAMES = ("receive", "response_donor", "physical_donor", "blend25", "blend50", "consensus", "orthogonal_guard")
RESPONSE, PHYSICAL, FIRST_FUSION = 1, 2, 3
MODELS = ("relative", "protected")
FEATURES = cross.FEATURES + cross.PHYSICAL + 5


def fold_sum(x):
    return x.unflatten(1, (oracle.GROUPS, -1)).unflatten(2, (-1, 2)).sum(2)


def fold_evidence(adjoint, pool, supported, scale, response, physical):
    weight = supported * scale
    local = (adjoint[:, :, None] * pool.conj()).real.mean(-1) * weight[..., None]
    gradients = fold_sum(local)
    agreement = F.cosine_similarity(gradients[:, :, 0], gradients[:, :, 1], dim=-1, eps=1e-8)
    old = fold_sum((adjoint * response.conj()).real.mean(-1) * weight)
    new = fold_sum((adjoint * physical.conj()).real.mean(-1) * weight)
    edge = (new - old) / (new.abs() + old.abs()).clamp_min(1e-8)
    trust = agreement.clamp(0., 1.) * edge.amin(-1).clamp(0., 1.)
    return agreement, edge, trust


def directions(y, ref, pool, support, norm, response_grad):
    level = eq.power(y).sqrt().clamp_min(1e-7)
    width = pool.shape[-1]
    h, e, drift = cross.crossfit(y, ref, width)
    adjoint = cross.adjoint(e, h).unflatten(1, (-1, width))
    physical_grad = cross.crossfit_gradient(e, h, pool, norm, support)
    receive, donor = (0, 4), (1, 2, 3, 5)

    def solve(basis, gradient):
        return eq.unit_direction(oracle.gram_direction(pool[:, :, basis], norm, level, support, gradient[:, :, basis]))

    r, a, b = solve(receive, response_grad), solve(donor, response_grad), solve(donor, physical_grad)
    cos = (a * b.conj()).real.mean(-1).clamp(-1., 1.)
    agree, edge, trust = fold_evidence(adjoint, pool[:, :, donor], support, norm / level[:, None], a, b)
    group_width = support.shape[1] // oracle.GROUPS
    strength = trust.repeat_interleave(group_width, dim=1)[..., None]

    def blend(weight):
        step = a * (1.-weight) + b * weight
        return torch.where((eq.power(step)>1e-10)[...,None], eq.unit_direction(step), a)

    orth = b - cos[..., None] * a
    safeguarded = eq.unit_direction(a + (.60 * strength) * orth)
    all_directions = torch.stack((r, a, b, blend(.25), blend(.50), blend(.65*strength), safeguarded), 1)
    patch = DOSE * all_directions * norm[:, None, :, None]
    ref_win = ref.unflatten(-1, (-1, width))
    safe = (patch.abs() <= eq.AMP_CAP * ref_win[:, None].abs() + 1e-8).all(-1).all(1)
    active = support & safe & (eq.power(all_directions)>1e-14).all(1)
    wave = ref_win[:, None] + patch * active[:, None, :, None]
    expected = DOSE * norm[:, None] * active[:, None]
    actual = eq.power(wave - ref_win[:, None]).sqrt()
    if not bool(wave.isfinite().all()) or ((expected-actual).abs()/level[:,None,None]).amax() > 1e-6:
        raise ValueError("Donor fusion changed matched RMS or produced invalid IQ")
    group_features = torch.cat((agree[..., None], edge, trust[..., None]), -1).repeat_interleave(group_width, dim=1)
    evidence = torch.cat((cos[..., None], group_features), -1)
    return wave.flatten(-2), active, h, e, drift, evidence


@torch.no_grad()
def observe(y, paths, parent, direction, rank, previous_cutoff):
    end, mid, anchor, ref, pool, support, norm = group.extract(y, paths, parent)
    info = group.features(y, end, mid, anchor, ref, pool, support, norm)
    z, embedding = direction(raw.observation(y, end, mid, anchor, ref, pool, support, norm, info)[-1])
    grad = z.clamp(-7., 7.).sinh() * group.SCALE
    old_actions, f, old_support = fixed.waves(y, ref, pool, support, norm, grad)
    context = torch.cat((info.mean(1), embedding), 1)
    f = f.masked_fill(~old_support[:, None, :, None], 0.).half().float()
    value = fixed.utility(rank(f, context, old_support), protect=True)
    highest, selected = value.max(1)
    i = torch.arange(len(y), device=y.device)
    previous = torch.where(((highest > previous_cutoff)&old_support.any(1))[:, None], old_actions[i, selected], ref)
    waves, valid, h, residual, drift, extras = directions(y, ref, pool, support, norm, grad)
    # All reported same-window ablations, including the previous direction, share this support.
    common = valid & old_support
    width = pool.shape[-1]
    mask = common.repeat_interleave(width, dim=1)
    same_dose_previous = torch.where(mask, old_actions[i, selected], ref)
    waves = torch.where(mask[:, None], waves, ref[:, None])
    valid_delta = eq.power((waves - waves[:, RESPONSE:RESPONSE+1]).unflatten(-1, (-1, width))).sqrt()
    distinct = (valid_delta / eq.power(y).sqrt().clamp_min(1e-7)[:, None, None] > 1e-6).any(-1)
    local = cross.describe(y, waves, ref, end[i,1-anchor], h, residual, drift, width)
    feature = torch.cat((local, extras[:, None].expand(-1, len(NAMES), -1, -1)), -1)
    feature = feature.masked_fill(~common[:, None, :, None], 0.).half()
    return end, ref, waves, common, context, feature, highest, previous, same_dose_previous, distinct


class FusionRank(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.LayerNorm(2 * FEATURES), nn.Linear(2 * FEATURES, 64), nn.SiLU(),
                                   nn.Linear(64, 48), nn.SiLU())
        self.context = nn.Sequential(nn.LayerNorm(group.FEATURES + 128), nn.Linear(group.FEATURES + 128, 72), nn.SiLU())
        self.head = nn.Sequential(nn.LayerNorm(168), nn.Linear(168, 88), nn.SiLU(), nn.Linear(88, 4))

    def forward(self, features, context, support):
        old = features[:, RESPONSE:RESPONSE+1].expand_as(features)
        x = self.local(torch.cat((features, features-old), -1))
        mask = support[:, None, :, None]
        average = (x * mask).sum(2) / support.sum(1).clamp_min(1)[:, None, None]
        maximum = (x * mask).amax(2)
        c = self.context(context)[:, None].expand(-1, x.shape[1], -1)
        return self.head(torch.cat((average, maximum, c), -1))


def merit(output, model):
    harm, _, gain = (output[..., :3] - output.new_tensor((3.,1.,3.)).log()).softmax(-1).unbind(-1)
    return gain - (2.5 if model == "protected" else 1.) * harm + .12 * output[..., 3]


@torch.no_grad()
def cache(project, side, paths, parent, direction, rank, reader, bank, rows, batch, kind):
    cut = cross.previous.cutoff(project, side)
    classes = dual.identity.CLASSES_PER_SIDE[side]
    if kind != "cal":
        label = torch.cat([reader(y.cuda()) for y in bank["clean"][rows.tolist()].split(batch)]).argmax(1)
    if kind == "held":
        model, amp, dose, limit = compact.teacher(project,side)
    panels = []
    for scene, packets in enumerate(prior.prev.source_views(project,side,bank,rows)):
        parts = []
        for i in range(0,len(packets),batch):
            y = packets[i:i+batch].cuda()
            end, ref, waves, support, context, f, score, previous, old_dir, distinct = observe(y, paths, parent, direction, rank, cut)
            hit = torch.empty((len(y),0), device=y.device, dtype=torch.bool)
            margin = torch.empty((len(y),0), device=y.device)
            if kind != "cal":
                all_waves = torch.cat((ref[:,None], waves), 1)
                if kind == "held":
                    p = torch.stack((end[:,0 if side == "wisig" else 1], compact.forward(model,amp,dose,limit,y), previous, old_dir),1)
                    all_waves = torch.cat((all_waves,p),1)
                logits = study.classified(reader, all_waves, batch, classes)
                target = label[i:i+len(y)]
                hit = logits.argmax(2) == target[:, None]
                margin = stage.target_margin(logits,target)
            parts.append(tuple(x.cpu() for x in (f,context,support,score,hit,margin,distinct)))
        pane = tuple(torch.cat(z) for z in zip(*parts,strict=True))
        if not all(bool(t.isfinite().all()) for t in pane):
            raise ValueError("Nonfinite constrained donor candidate evidence")
        panels.append(pane)
        print("PAWR_DONOR_FUSION_CACHE",side,kind,scene,len(rows),flush=True)
    return panels


def fit(data, side, mode):
    x, context, support, _, hit, margin, _ = (torch.cat(z) for z in zip(*data,strict=True))
    actions, old = hit[:,1:], hit[:,1+RESPONSE]
    event = actions.long() - old.long()[:,None]
    gap = ((margin[:,1:] - margin[:,1+RESPONSE:2+RESPONSE]) / .22).asinh()
    eligible = torch.where(support.any(1))[0]
    rare = torch.where(support.any(1) & (event[:,PHYSICAL:] != 0).any(1))[0]
    if not len(eligible):
        raise ValueError("No physical support for fitting donor fusion")
    rng = torch.Generator().manual_seed(SEED)
    torch.manual_seed(SEED)
    model = FusionRank().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.00045, weight_decay=.005)
    for step in range(1,STEPS+1):
        j = eligible[torch.randint(len(eligible),(64,),generator=rng)]
        w = torch.ones(len(j),device="cuda")
        if len(rare):
            j = torch.cat((j,rare[torch.randint(len(rare),(16,),generator=rng)]))
            w = (.8 + .2 * len(eligible)/len(rare) * (event[j,PHYSICAL:] != 0).any(1)).float().cuda().reciprocal()
        z = model(x[j].float().cuda(),context[j].cuda(),support[j].cuda())[:, PHYSICAL:]
        target = event[j,PHYSICAL:].cuda()
        ce = F.cross_entropy(z[...,:3].transpose(1,2),target+1,weight=z.new_tensor((3.,1.,3.)),reduction="none")
        cont = F.smooth_l1_loss(z[...,3],gap[j,PHYSICAL:].cuda(),reduction="none")
        better = target[:,:,None] > target[:,None,:]
        bad = 1. + (1.5 if mode == "protected" else 0.) * (target[:,None,:] < 0)
        value = merit(z,mode)
        pair = (F.softplus(.10 + value[:,None,:] - value[:,:,None]) * better * bad).sum((1,2)) / better.sum((1,2)).clamp_min(1)
        loss = (((ce + .60*cont).mean(1) + .35*pair) * w).sum() / w.sum()
        dual.step_update(loss,opt,list(model.parameters()))
        opt.step()
        if step in (1,700,1700,STEPS):
            print("PAWR_DONOR_FUSION_FIT",side,mode,step,float(loss.detach()),flush=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def selected(models, pane, batch):
    x,c,s,*_ = pane
    result = {}
    for name, net in zip(MODELS,models,strict=True):
        scores = []
        for a,b,d in zip(x.split(batch),c.split(batch),s.split(batch),strict=True):
            score = merit(net(a.cuda().float(),b.cuda(),d.cuda())[:,PHYSICAL:],name)
            v,i = score.max(1)
            scores.append(torch.where(v > 0., i+PHYSICAL, RESPONSE).cpu())
        result[name] = torch.cat(scores)
    return result


def calibration(panes):
    eligible = torch.cat([p[3][p[2].any(1)] for p in panes[1:]])
    if not len(eligible):
        raise ValueError("No active source-U packets for coverage calibration")
    return torch.quantile(eligible,torch.tensor([1-r for r in RATES]))


def evaluate(models, pane, cuts, batch):
    _,_,support,score,hit,_,different = pane
    active = support.any(1)
    ref = hit[:,0]
    options = hit[:,1:1+len(NAMES)]
    native,pawr,previous,old_matched = hit[:,-4:].T
    available = torch.where(active)[0]
    ordered = available[score[available].argsort(descending=True,stable=True)]
    methods = {k:torch.full_like(score,j,dtype=torch.long) for j,k in enumerate(NAMES)} | selected(models,pane,batch)
    every = torch.ones_like(ref)
    compare = fixed.robust.compare
    i = torch.arange(len(ref))
    all_rates = {}
    for j, rate in enumerate(RATES):
        top = torch.zeros_like(active)
        top[ordered[:round(rate*len(ref))]] = True
        views = all_rates[str(rate)] = {}
        for label, edit in (("matched",top),("calibrated",active&(score>cuts[j])),("all",active)):
            result = views[label] = dict(writes=int(edit.sum()),windows=int(support[edit].sum()),modes={})
            previous_common = torch.where(edit,old_matched,ref)
            result["old_equal"] = dict(correct=int(previous_common.sum()),vs_ref=compare(old_matched,ref,edit),
                                      vs_native=compare(previous_common,native,every),vs_pawr=compare(previous_common,pawr,every))
            for key, action in methods.items():
                repaired = options[i,action]
                final = torch.where(edit,repaired,ref)
                result["modes"][key] = dict(correct=int(final.sum()),vs_ref=compare(repaired,ref,edit),
                    vs_native=compare(final,native,every),vs_pawr=compare(final,pawr,every),vs_previous=compare(final,previous,every),
                    vs_old_equal=compare(repaired,old_matched,edit),vs_response=compare(repaired,options[:,RESPONSE],edit),
                    vs_physical=compare(repaired,options[:,PHYSICAL],edit),vs_receive=compare(repaired,options[:,0],edit),
                    distinct=int((edit&different[i,action]).sum()),chosen=torch.bincount(action[edit],minlength=len(NAMES)).tolist())
    possible = ~ref & active
    baseline_options = options[:,:FIRST_FUSION].any(1)
    extra = possible & ~baseline_options & options[:,FIRST_FUSION:].any(1)
    return dict(rows=len(ref),native=int(native.sum()),pawr=int(pawr.sum()),reference=int(ref.sum()),previous=int(previous.sum()),
          available=len(available),oracle_base=int((possible&baseline_options).sum()),oracle_all=int((possible&options.any(1)).sum()),
          oracle_fusion_increment=int(extra.sum()),rates=all_rates)


def run(project,side,out,batch):
    start = time.perf_counter()
    paths,parent = prior.source_parent(project,side)
    teacher = dual.identity.reader(project,side)
    study.smoke(paths,parent,teacher,side)
    direction,rank = fixed.robust.frozen_raw(project,side),adoption.load_rank(project,side)
    bank,(fit_rows,cal,*hold) = adoption.source(project,side,sizes=SIZES,seed=SEED,exclude_adoption=True,
                                               exclude_partitions=((cross.SIZES,cross.SEED),))
    train = cache(project,side,paths,parent,direction,rank,teacher,bank,fit_rows,batch,"fit")
    models = [fit(train,side,mode) for mode in MODELS]
    del train
    cuts = calibration(cache(project,side,paths,parent,direction,rank,teacher,bank,cal,batch,"cal"))
    compact.save(out/"donor-fusion.pt",dict(side=side,models=[m.state_dict() for m in models],modes=MODELS,actions=NAMES,cuts=cuts,dose=DOSE))
    results = [[evaluate(models,p,cuts,batch) for p in cache(project,side,paths,parent,direction,rank,teacher,bank,rows,batch,"held")] for rows in hold]
    dual.bench.write_json(out/"source-u.json",dict(side=side,train=len(fit_rows),calibration=len(cal),hold=[len(r) for r in hold],
        panels=results,dose=DOSE,elapsed_seconds=time.perf_counter()-start,claim="Fresh source U pseudo-identity, same-waveform reference and exact local RMS; no V."))
    print("PAWR_DONOR_FUSION_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--batch",type=int,default=12)
    a=p.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch)
