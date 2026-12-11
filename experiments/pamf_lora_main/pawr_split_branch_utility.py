"""Learn branch-local stage utility and adapt the two recovery contributions at equal dose."""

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


geo, component, route, mix, native, q = endpoint.geo, turn.component, turn.route, turn.mix, turn.native, turn.q
DOSE, RATES = turn.DOSE, turn.RATES
SEED, BRANCH_STEPS, MIX_STEPS = 2026121803, 700, 1800
OPTIONS = ("split", "paired", "direct_a", "direct_b", "fresh_a", "fresh_b",
           "wave_utility", "shape_utility", "protected_utility", "observed")
UPGRADES = ("fresh_a", "fresh_b")
FEATURES = 13


def clips(y, terms, ref, width):
    """Endpoint-local evidence stays in the direct, shared-reference IQ gauge."""
    r = ref.unflatten(-1, (-1, width))
    x = y.unflatten(-1, (-1, width))
    b = terms.unflatten(-1, (-1, width)).permute(0, 3, 1, 2, 4)
    scale = q.eq.power(x).clamp_min(1e-7).sqrt()
    axes = q.eq.unit_direction(b)
    raw_line = (x - r) / scale[..., None]
    ref_line = r / scale[..., None]
    strength = q.eq.power(b).sqrt() / scale[:, :, None, None]
    radial = ref_line / ref_line.abs().clamp_min(.03)
    amplitude = (axes*radial[:, :, None, None].conj()).real
    phase = (axes*radial[:, :, None, None].conj()).imag
    signal = mix.correlations(axes, raw_line[:, :, None, None])
    envelope = mix.correlations(axes, ref_line[:, :, None, None])
    dphase = (axes * torch.roll(axes, 1, -1).conj())[..., 1:].mean(-1)
    agree = mix.correlations(axes, axes.flip(2))
    current = mix.correlations(axes, torch.roll(axes, 2, 3))
    coherent = mix.correlations(axes, torch.roll(axes, 1, 1))
    local = q.eq.power(raw_line).clamp_min(1e-8).log().clamp(-9., 4.)
    valid = strength > 1e-5
    tags = strength.new_tensor(((1., 0.), (0., 0.), (1., 1.), (0., 1.)))
    early, fresh = (a[None, None, None].expand_as(strength) for a in tags.T)
    f = torch.stack((signal, envelope, amplitude.square().mean(-1), phase.square().mean(-1), dphase.real,
        dphase.imag, agree, current, coherent, (strength+.01).log(), local[:, :, None, None].expand_as(strength),
        early, fresh), -1).clamp(-12., 12.)
    return axes, valid, f, scale


class Utility(nn.Module):
    """Shared branch scoring with local, packet-wide and opposing-branch evidence."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.LayerNorm(FEATURES), nn.Linear(FEATURES, 32), nn.SiLU(), nn.Linear(32, 24))
        self.final = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 32), nn.SiLU(), nn.Linear(32, 2))

    def forward(self, f, support):
        z = self.local(f)
        mask = support[:, :, None, None, None]
        whole = (z*mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)
        near = ((torch.roll(z, 1, 1)*torch.roll(mask, 1, 1)) + 2.*z +
                (torch.roll(z, -1, 1)*torch.roll(mask, -1, 1))) / 4.
        # Do not use the last window as temporal context for the first, or the reverse.
        near = near.clone()
        near[:, 0] -= z[:, -1]*mask[:, -1]/4.
        near[:, -1] -= z[:, 0]*mask[:, 0]/4.
        peer = z.flip(2).mean(3, keepdim=True)
        raw = self.final(torch.cat((z, whole.expand_as(z), near, peer.expand_as(z)), -1))
        estimate = .65 * raw[..., 0].tanh()
        reliability = raw[..., 1].sigmoid()
        return estimate, reliability


def quadratic(c, matrix):
    return torch.einsum("...i,...ij,...j->...", c, matrix, c)


def unit_coeff(c, matrix):
    return c / quadratic(c, matrix).clamp_min(1e-8).sqrt()[..., None]


def weights(estimate, reliability, allowed, gram, *, protected=False):
    score = estimate.abs()*reliability
    signs = (estimate/.055).tanh()
    logits = (14.*score).masked_fill(~allowed, -60.)
    c = logits.softmax(3)*signs*allowed
    # The frozen direct mixture is the default when the learned evidence is ambiguous.
    anchor = c.new_tensor(((1., 0., 0., 0.), (0., 1., 0., 0.))).expand_as(c)*allowed
    fallback = allowed.float()/allowed.sum(3, keepdim=True).clamp_min(1)
    anchor = torch.where(anchor.any(3, keepdim=True), anchor, fallback)
    blend = .68 if protected else .08
    c = (1.-blend)*c+blend*anchor
    d, g = c.unbind(2)
    parts = torch.stack((F.pad(d, (0, 4)), F.pad(g, (4, 0))), 2)
    normal = quadratic(parts, gram[:, :, None]).clamp_min(1e-8).sqrt()
    parts = parts/normal[..., None]
    predicted = (parts*estimate.flatten(2)[:, :, None]).sum(-1)
    power = (parts[:, :, 0] * (gram @ parts[:, :, 1, :, None]).squeeze(-1)).sum(-1)
    cross = power.clamp(-.94, .94)
    d, g = predicted.unbind(2)
    d, g = 1.18*d-cross*g, 1.18*g-cross*d
    alpha = torch.stack((d,g), -1)
    alpha = (1.-blend)*(6.*alpha).softmax(-1)+.5*blend
    total = unit_coeff((parts*alpha[..., None]).sum(2), gram)
    return torch.cat((total[:, :, None], parts), 2), alpha


def matched_truth(y, ref, clean, axes, mask, scale, valid):
    width = axes.shape[-1]
    desired, quality = mix.local.align_pair(clean, ref, width)
    target = desired / scale[..., None]
    base = ref.unflatten(-1, (-1, width))/scale[..., None]
    dense = mix.correlations(axes, (target-base)[:, :, None, None])
    axial = DOSE*axes
    before = base[:, :, None, None]
    lag, power = geo.signature(target)
    sl, sp = geo.signature(before - axial)
    pl, pp = geo.signature(before + axial)
    lag_delta = ((sl-lag[:, :, None, None]).abs().square()-(pl-lag[:, :, None, None]).abs().square()).mean(-1)
    spec_delta = ((sp-power[:, :, None, None]).square()-(pp-power[:, :, None, None]).square()).mean(-1)
    shape = (1.8*lag_delta+1.0*spec_delta)/(4.*DOSE)
    reliable = mask * ((quality-.24)/.60).clamp(0,1) * valid.any(3).all(2)
    return dense.clamp(-1.,1.), shape.clamp(-.35,.35), reliable


def paired_input(y, refs, previous, newer, support):
    ref = refs[:, 1]
    width = ref.shape[-1]//support.shape[-1]
    _, p = endpoint.trace_edits(previous)
    _, r = endpoint.trace_edits(newer)
    stages = torch.stack((p[:, :2],p[:, 2:],r[:, :2],r[:, 2:]), 2)
    axes, valid, f, scale = clips(y, stages, ref, width)
    matrix = mix.gram(axes.flatten(2, 3))
    return axes, valid, f, matrix, scale


@torch.no_grad()
def unfold_input(y, modules, state, paired):
    reference, previous, new = native.trace_variants(state[0], y, modules)
    end, middle = reference
    refs, menu, _, _, support, a, cl = q.observe(y, lambda _: (end[:, 0], middle[:, 0]), *state[1:])
    record = paired_input(y, refs, previous, new, support)
    ref = refs[:, 1]
    width = ref.shape[-1]//support.shape[-1]
    split = (menu[:, (2,0,1)]-ref[:,None]).unflatten(-1, (-1,width))
    (old, _), (current, usable) = mix.stage_basis(y, ref, end, middle, width)
    f, g, h, grad, _ = mix.features(y, ref, current, usable)
    continuous, _ = mix.branch_proposals(old, current, (f,g,h,grad), paired)
    return refs, split, continuous[:, (3,4,5)], record, support, a[:,1], cl


@torch.no_grad()
def fit_cache(project, side, modules, state, paired, bank, rows, batch):
    clean = bank["clean"][rows.tolist()]
    data = []
    for view, signals in enumerate(q.prior.prev.source_views(project, side, bank, rows)):
        if not view:
            continue
        for i in range(0,len(rows),batch):
            y = signals[i:i+batch].cuda()
            refs, _, _, (axes, valid, f, matrix, scale), support, *_ = unfold_input(y, modules, state, paired)
            wave, shape, reliability = matched_truth(y, refs[:, 1], clean[i:i+len(y)].cuda(), axes, support, scale, valid)
            data.append((f.half().cpu(), valid.cpu(), matrix.half().cpu(), support.cpu(),
                         wave.half().cpu(), shape.half().cpu(), reliability.cpu()))
        print("PAWR_BRANCH_UTILITY_FIT_VIEW", side, view, len(rows), flush=True)
    cache = tuple(torch.cat(z) for z in zip(*data,strict=True))
    if not bool((cache[-1]>0).any() and torch.isfinite(cache[-1]).all()):
        raise ValueError("No legal paired geometry for branch utility fitting")
    return cache


def train_mix(cache, side):
    models = nn.ModuleDict({key:Utility() for key in ("wave", "shape")}).cuda()
    for name, model in models.items():
        rng = torch.Generator().manual_seed(SEED)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.00046, weight_decay=.012)
        for step in range(1, MIX_STEPS+1):
            selected = torch.randint(len(cache[0]), (48,), generator=rng)
            f, valid, matrix, support, wave, shape, quality = (t[selected].cuda() for t in cache)
            z, confidence = model(f.float(), support)
            target = wave.float() if name=="wave" else wave.float()+shape.float()
            coefficients, _ = weights(z, confidence, valid, matrix.float(), protected=name=="shape")
            gain = (target.flatten(2)[:, :, None]*coefficients).sum(-1)
            joint, dura, real_gain = gain.unbind(2)
            mu = quality[:, :, None, None]*valid
            regression = F.smooth_l1_loss(z, target.clamp(-.65,.65), reduction="none", beta=.06)
            calibrated = F.binary_cross_entropy(confidence, (target.abs()>.025).float(), reduction="none")
            fit = ((regression+.04*calibrated)*mu).sum()/mu.sum().clamp_min(1.)
            paired = F.softplus(-3.*joint)
            if name == "shape":
                paired = paired + .60*F.softplus(5.*(dura.maximum(real_gain)-joint))
            loss = fit + .36*(paired*quality).sum()/quality.sum().clamp_min(1.)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if step in (1,600,1200,MIX_STEPS):
                if not bool(loss.isfinite()):
                    raise ValueError("Nonfinite branch utility")
                print("PAWR_BRANCH_UTILITY_FIT", side, name, step, float(loss.detach()), flush=True)
    return models.eval().requires_grad_(False)


def assemble(axes, named):
    d = axes[:, :, 0, named[0]]
    g = axes[:, :, 1, named[1]]
    return torch.stack((d+g, d, g), 1)


@torch.no_grad()
def observe(y, modules, state, paired, models):
    refs, split, continuous, (axes, valid, f, matrix, _), support, a, cl = unfold_input(y, modules, state, paired)
    # The four reference combinations use the same fixed total dose as every learned correction.
    direct_a, direct_b, fresh_a, fresh_b = (assemble(axes, pair) for pair in ((0,1),(1,0),(2,3),(3,2)))
    wave = models["wave"](f, support)
    shape = models["shape"](f, support)
    decisions = (weights(*wave, valid, matrix), weights(*shape, valid, matrix),
                 weights(*shape, valid, matrix, protected=True))
    learned = tuple((c.to(axes.dtype) @ axes.flatten(2,3)).transpose(1,2) for c, _ in decisions)
    refs_old = (split, continuous, direct_a, direct_b, fresh_a, fresh_b, *learned)
    h, residual, _ = q.cg.cross.crossfit(y, refs[:,1], axes.shape[-1])
    observed = turn.local_turn(y, torch.stack(refs_old,1), h, residual)
    controls = (*turn.component_controls(direct_a, fresh_a), *turn.component_controls(direct_b, fresh_b))
    arms = tuple(z[:,None].expand(-1,3,-1,-1) for z in controls)
    waves, support, _ = component.render(y, refs[:,1], torch.stack((*refs_old, observed, *arms),1), support)
    return refs, waves[:, :len(OPTIONS)], waves[:, len(OPTIONS):, 0], support, a, cl, decisions


def summarize(pane, threshold, clean_cut):
    hit, s, a, cl = pane
    raw, ref, official, fixed = hit[:, :4].T
    boundary = 4+3*len(OPTIONS)
    both, dura, gain = hit[:,4:boundary].unflatten(1,(len(OPTIONS),3)).unbind(2)
    controls = hit[:,boundary:]
    eligible = s.any(1)
    every = torch.ones_like(eligible)
    old = both[:,:4].any(1)
    new = both[:,4:-1].any(1)&~old
    exclusive = new&~(dura.any(1)|gain.any(1)|controls.any(1))
    fallback = torch.where(cl>=clean_cut,raw,ref)
    compare = q.ratio.residual.fixed.robust.compare
    result = dict(rows=len(hit),native=int(official.sum()),pawr=int(fixed.sum()),ref=int(ref.sum()),
                  support=int(eligible.sum()),windows=int(s.sum()),coverage={})
    for i,rate in enumerate(RATES):
        result["coverage"][str(rate)] = page = {}
        for mode,write in (("fixed",eligible&(a>threshold[i])),("matched",q.stage.ranked_write(eligible,a,rate))):
            detail = page[mode] = dict(writes=int(write.sum()),previous=int((write&~ref&old).sum()),
                novel=int((write&~ref&new).sum()),exclusive=int((write&~ref&exclusive).sum()),
                vs_direct=int((write&~both[:,2]&both.any(1)).sum()),options={},replacements={})
            for j,name in enumerate(OPTIONS):
                chosen = torch.where(write,both[:,j],fallback)
                detail["options"][name] = dict(vs_native=compare(chosen,official,every),
                    vs_pawr=compare(chosen,fixed,every),vs_direct=compare(both[:,j],both[:,2],write),
                    vs_dura=compare(both[:,j],dura[:,j],write),vs_gain=compare(both[:,j],gain[:,j],write))
            for j,name in enumerate(UPGRADES):
                chosen = both[:,4+j]
                detail["replacements"][name] = dict(both=compare(chosen,both[:,2+j],write),
                    dura=compare(chosen,controls[:,2*j],write),gain=compare(chosen,controls[:,2*j+1],write))
    return result


@torch.no_grad()
def evaluate(project, side, modules, state, paired, models, reader, bank, rows, batch, threshold, clean_cut):
    clean = bank["clean"][rows.tolist()]
    pseudo = torch.cat([reader(c.cuda()).argmax(1).cpu() for c in clean.split(batch)])
    pa, amp, dose, limit = q.compact.teacher(project,side)
    result=[]
    for view, signals in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        parts, choice = [], []
        for i in range(0,len(rows),batch):
            y = signals[i:i+batch].cuda()
            refs, waves, controls, support, a, cl, mixdecisions = observe(y,modules,state,paired,models)
            official = refs[:,2 if side=="wisig" else 3]
            fixed = q.compact.forward(pa,amp,dose,limit,y)
            iq = torch.cat((torch.stack((y,refs[:,1],official,fixed),1),waves.flatten(1,2),controls),1)
            pred = q.study.classified(reader,iq,batch,q.dual.identity.CLASSES_PER_SIDE[side]).argmax(2).cpu()
            parts.append((pred==pseudo[i:i+len(y),None],support.cpu(),a.cpu(),cl.cpu()))
            write = support & (a>threshold[-1].item())[:,None]
            values = []
            for weights_by_stage, ratio in mixdecisions:
                ratio = ratio[...,0]
                c = weights_by_stage[:,:,0].unflatten(2,(2,4)).abs()
                mass = c[...,2:].sum((2,3))/c.sum((2,3)).clamp_min(1e-8)
                values.append(torch.stack(tuple(t[write].sum() for t in
                    (ratio,(ratio>.55).float(),(ratio<.45).float(),mass)),0))
            choice.append(torch.stack(values).cpu())
        record=summarize(tuple(torch.cat(t) for t in zip(*parts,strict=True)),threshold,clean_cut)
        record["choices"]=torch.stack(choice).sum(0).tolist()
        result.append(record)
        print("PAWR_BRANCH_UTILITY_U_VIEW",side,view,len(rows),flush=True)
    return result


def roles(project,side):
    exclude = tuple(((450,450),s) for s in
                   (mix.local.SEED,mix.SEED,route.SEED,component.SEED,turn.SEED,geo.SEED,endpoint.SEED))
    bank, fit, _, held, panels = native.partition_roles(project,side,hold_seed=SEED,additional_exclusions=exclude)
    order = fit[np.random.default_rng(native.SEED).permutation(len(fit))]
    if len(order) != 1800:
        raise ValueError("Unexpected prior 1589 fit roles")
    return bank,order[:900],order[900:1500],held,panels


def run(project,side,out,batch):
    start=time.perf_counter()
    paths, selector = q.prior.source_parent(project,side)
    reader = q.dual.identity.reader(project,side)
    q.study.smoke(paths,selector,reader,side)
    state = (paths, selector, q.ratio.adoption.load_rank(project, side), q.ratio.residual.fixed.robust.frozen_raw(project, side),
             q.ratio.load_paths(project, side), q.m.frozen_gates(project, side), q.cg.cross.previous.cutoff(project, side))
    reference, paired, threshold, clean_cut = route.parent_models(project,side)
    parent = endpoint.load_parent(project,side,threshold,clean_cut)
    fresh = deepcopy(parent).train().requires_grad_(True)
    modules = (reference,parent,fresh)
    choose_ref = partial(endpoint.common_reference,paths=paths,selector=selector)
    torch.manual_seed(SEED)
    with torch.no_grad():
        y=torch.randn(2,256 if side=="wisig" else 8192,device="cuda",dtype=torch.complex64)
        temporary = nn.ModuleDict({k:Utility() for k in ("wave","shape")}).cuda().eval()
        refs,waves,controls,support,*_=observe(y,modules,state,paired,temporary)
        torch.testing.assert_close(choose_ref(y),refs[:,1],rtol=3e-5,atol=3e-6)
        torch.testing.assert_close(waves[:,2:4],waves[:,4:6],rtol=3e-5,atol=3e-6)
        if waves.shape!=(2,len(OPTIONS),3,y.shape[-1]) or controls.shape!=(2,4,y.shape[-1]) or not bool(waves.isfinite().all()):
            raise ValueError("Unexpected same-dose branch utility controls")
        del temporary
    print("PAWR_BRANCH_UTILITY_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    bank,branch,fit,held,panels=roles(project,side)
    cache = native.fit_cache(project,side,paths,bank,branch,batch,reference=choose_ref)
    traces = native.train(paths,fresh,cache,side,objective=partial(endpoint.transport_loss,method="direct"),
                          steps=BRANCH_STEPS,seed=SEED,lr=.00020,uses_reference=True)
    fresh.eval().requires_grad_(False)
    del cache
    models = train_mix(fit_cache(project,side,modules,state,paired,bank,fit,batch), side)
    q.compact.save(out/"branch-utility.pt",dict(side=side,parent=endpoint.PARENT,dose=DOSE,
        options=OPTIONS, adapter=fresh.state_dict(), mixture=models.state_dict(), threshold=threshold,clean_cut=clean_cut))
    panels_data = [evaluate(project,side,modules,state,paired,models,reader,held,ids,batch,threshold,clean_cut) for ids in panels]
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,branch_fit=len(branch),mixture_fit=len(fit),
        hold=[len(ids) for ids in panels],dose=DOSE,options=OPTIONS,traces=traces,panels=panels_data,
        elapsed_seconds=time.perf_counter()-start,claim="Only own-side U; paired waveform optimization and frozen clean pseudo-class readouts."))
    print("PAWR_BRANCH_UTILITY_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("run",type=Path)
    a=p.parse_args()
    out=a.run/a.side
    if (out/"branch-utility.pt").exists() or (out/"source-u.json").exists():
        raise FileExistsError("Branch utility output already exists")
    run(a.project,a.side,out,24 if a.side=="wisig" else 8)
