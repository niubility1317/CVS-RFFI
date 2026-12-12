"""Refine the internal DURA solve and real-gain spectrum on separate paired source IQ."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_stage_dose_policy as previous


q = previous.q
net = q.dual.net
SEED, STEPS, DOSE = 2026121723, 1400, .003
NAMES = ("early", "late")
FAMILIES = ("early_early", "early_late", "late_early", "late_late")
ARMS = ("original", "dura_refined", "gain_refined", "both", "dura_only", "gain_only")
RATES = (.05, .20, .50)


def adapter(inputs, outputs, *, spectral=False):
    mode = "circular" if spectral else "zeros"
    model = nn.Sequential(
        nn.Conv1d(inputs, 24, 7, padding=3, padding_mode=mode), nn.SiLU(),
        nn.Conv1d(24, 24, 5, padding=4, dilation=2, padding_mode=mode), nn.SiLU(),
        nn.Conv1d(24, outputs, 3, padding=1, padding_mode=mode),
    )
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


def models():
    return nn.ModuleDict({
        "dura_early": adapter(11, 2),
        "dura_late": adapter(11, 3),
        "gain_early": adapter(8, 1, spectral=True),
        "gain_late": adapter(8, 2, spectral=True),
    }).cuda()


def gain_input(paths, y):
    gain = paths.gain
    frames = y.unflatten(-1, (8, y.shape[-1] // 8))
    if hasattr(gain, "tracker") and y.shape[-1] == 8192:
        tracked, rotation, coherent, *_ = gain.tracker.track(torch.stack((frames.real, frames.imag), 2))
        coherent = coherent.unsqueeze(-1)
        rms = q.eq.power(tracked).clamp_min(1e-8).sqrt().unsqueeze(-1)
        observed = tracked / rms
    else:
        rotation = torch.ones_like(frames[..., :1])
        rms = q.eq.power(frames).clamp_min(1e-8).sqrt().unsqueeze(-1)
        observed = frames / rms
        coherent = (observed[..., 1:] * observed[..., :-1].conj()).mean(-1, keepdim=True).abs().clamp(0, 1)
    edges = torch.cat((frames[..., :24], frames[..., -24:]), -1)
    coarse = gain.core(observed, coherent, rms, edges)[-1]
    innovation = gain.core.innovation if hasattr(gain, "tracker") else gain.innovation
    return observed, observed + .5 * (coarse - observed), rotation, rms, innovation


def spectral_features(y, estimate, error, gain):
    level = y.abs().square().mean(-1, keepdim=True).clamp_min(1e-6)
    local, shape, residual = ((z.abs().square() / level).log1p() for z in (y, estimate, error))
    shared = tuple(z.mean(1, keepdim=True).expand_as(z) for z in (local, shape, residual))
    cross = (estimate * y.conj()).imag / (level + estimate.abs() * y.abs())
    return torch.stack((local, shape, residual, *shared, cross, gain.real), -2)


def gain_branch(observed, mid, innovation, early=None, late=None):
    if early is None and late is None:
        return mid, mid + innovation(observed, mid)
    model = early if early is not None else late
    if getattr(model, "uses_magnitude_response", False):
        return model.restore(observed, mid, innovation)
    y, x, residual, gain, band = innovation.coefficients(observed, mid)
    f = spectral_features(y, x, residual, gain)
    if getattr(model, "uses_packet_frames", False):
        response = model(f)
    else:
        response = model(f.flatten(0, 1)).unflatten(0, observed.shape[:2])
    z = response.tanh()
    if early is not None:
        changed = mid + torch.fft.ifft(.14 * z[..., 0, :] * band * residual, norm="ortho")
        return changed, changed + innovation(observed, changed)
    added = torch.complex(.24 * z[..., 0, :], .10 * z[..., 1, :])
    revised = gain + added
    revised = revised / revised.abs().clamp_min(1.)
    return mid, mid + torch.fft.ifft(.5 * revised * band * residual, norm="ortho")


def dura_input(branch, y):
    from experiments.pamf_r46_cuda_graph.program import estimate

    raw = net.pair(y)
    coarse = branch.frozen.coarse(raw)
    action, variance = estimate(branch.frozen.estimator, raw, coarse)
    return coarse, action, variance


def dura_branch(branch, y, coarse, action, variance, early=None, late=None, late_solver=None):
    from experiments.pamf_r65_inference.program import reused_map

    raw = net.pair(y)
    current = net.complex_iq(coarse)
    logvar = (variance.log().clamp(-16, 4) / 8)[:, None, None].expand(-1, 1, y.shape[-1])
    level = q.eq.power(y).clamp_min(1e-8).sqrt()[:, None]
    stages = []
    for prior, model in zip(branch.prior, (early, late), strict=True):
        residual = y - action(current)
        adjoint = action.adjoint(residual)
        white = net.pair(adjoint)
        white = white / (white.square().mean((1, 2), keepdim=True) + 1e-6).sqrt()
        context = torch.cat((raw, coarse, net.pair(current), white, logvar), 1)
        guess = net.complex_iq(coarse + net.SCALE * prior(context))
        if model is None:
            current = reused_map(action, guess, current, variance[:, None], adjoint)
        else:
            proposal = net.pair((guess - current) / level).clamp(-6., 6.)
            z = model(torch.cat((context, proposal), 1)).tanh()
            guess = guess + .08 * level * net.complex_iq(z[:, :2])
            if model is late:
                shift = (.40 * z[:, 2]).expm1()
                if late_solver is None:
                    current = reused_map(action, guess, current, variance[:, None], adjoint,
                                         precision_shift=shift, measurement_innovation=residual)
                else:
                    current = late_solver(action, guess, current, variance[:, None], residual, shift)
            else:
                current = reused_map(action, guess, current, variance[:, None], adjoint)
        stages.append(current)
    return tuple(stages)


def pack_dura(y, result, observed, rotation, rms):
    if y.shape[-1] == 256:
        return tuple(z.reshape_as(y) for z in result)
    return tuple(q.dual.complex_from_frames(y, z.reshape_as(observed) - observed, rotation, rms) for z in result)


def traces(paths, adapted, y):
    return trace_variants(paths,y,(adapted,))[0]


def trace_variants(paths,y,adapters):
    observed, mid, rot, rms, innovation = gain_input(paths, y)
    tiles = observed.reshape(-1, 256) if y.shape[-1] != 256 else y
    inputs = dura_input(paths.dura, tiles)
    def branch_outputs(d_model,g_model):
        d_mid, d = pack_dura(y, dura_branch(paths.dura, tiles, *inputs, **d_model), observed, rot, rms)
        g_mid, g = gain_branch(observed, mid, innovation, **g_model)
        return (torch.stack((d,q.dual.complex_from_frames(y,g-observed,rot,rms)),1),
                torch.stack((d_mid,q.dual.complex_from_frames(y,g_mid-observed,rot,rms)),1))

    base=branch_outputs({}, {})
    results=[]
    for adapted in adapters:
        evolved=[branch_outputs({kind:adapted[f"dura_{kind}"]},{kind:adapted[f"gain_{kind}"]})
                 for kind in NAMES]
        end,middle=zip(base,*evolved,strict=True)
        results.append((torch.stack(end,1),torch.stack(middle,1)))
    return tuple(results)


def partition_roles(project, side, *, hold_seed=SEED, additional_exclusions=()):
    bank, fit, calibration, held, panels = previous.source_roles(project, side)
    if side == "wisig":
        cg, ratio, s = q.cg, q.ratio, previous.s
        sym, op = ratio.residual.symmetric, ratio.residual.symmetric.opportunity
        used = ((cg.cross.SIZES,cg.cross.SEED),(cg.fusion.SIZES,cg.fusion.SEED),
                (cg.profile.SIZES,cg.profile.SEED),(cg.SIZES,cg.SEED),(op.SIZES,op.SEED),
                (sym.SIZES,sym.SEED),(ratio.residual.SIZES,ratio.residual.SEED),
                ((450,450),ratio.SEED),((450,450),q.m.previous.spatial.SEED),
                ((450,450),q.m.previous.SEED),((450,450),q.m.SEED),((450,450),q.stage.SEED),
                ((450,450),q.SEED),((450,450),s.SEED),((450,450),previous.SEED))
        if hold_seed != SEED:
            used += (((450,450),SEED),)
        used += additional_exclusions
        held, panels = ratio.adoption.source(project, side, sizes=(450,450), seed=hold_seed,
                                            exclude_adoption=True, exclude_partitions=used)
    hold_ids = held["physical_u_rows"][np.concatenate(panels)]
    if not set(bank["physical_u_rows"][np.concatenate((fit, calibration))].tolist()).isdisjoint(hold_ids.tolist()):
        raise ValueError("Source fit and held physical IDs overlap")
    return bank, fit, calibration, held, panels


def source_roles(project, side):
    bank, fit, _, held, panels = partition_roles(project, side)
    train = fit[np.random.default_rng(SEED).permutation(len(fit))[:900]]
    return bank, train, held, panels


@torch.no_grad()
def fit_cache(project, side, paths, bank, rows, batch, *, reference=None):
    paired = bank["clean"][rows.tolist()]
    dura, gain = [], []
    for v, packets in enumerate(q.prior.prev.source_views(project, side, bank, rows)):
        for i in range(0, len(rows), batch):
            y, clean = packets[i:i+batch].cuda(), paired[i:i+batch].cuda()
            observed, mid, rot, rms, innovation = gain_input(paths, y)
            target = clean.unflatten(-1, observed.shape[-2:]) * rot.conj() / rms
            gx = net.aligned_reference(observed, target.flatten(-2)) if v else observed
            g0, g1 = gain_branch(observed, mid, innovation)
            clean_flag = torch.full((len(y),), v == 0, device=y.device)
            gain_items = (observed, mid, gx, g0, g1, clean_flag)
            if reference is not None:
                shared = reference(y)
                gain_ref = shared.unflatten(-1, observed.shape[-2:]) * rot.conj() / rms
                gain_items += (gain_ref,)
            gain.append(tuple(z.cpu() for z in gain_items))
            if side == "lora":
                # Rotate the sampled tile offset across packets and simulated views.
                offsets = (torch.arange(i, i+len(y), device=y.device) + v) % 4
                pick = offsets[:, None, None, None].expand(-1, 8, 1, 256)
                tiles, dt = (x.unflatten(-1, (4,256)).gather(2, pick).reshape(-1, 256)
                             for x in (observed, target))
            else:
                tiles, dt = y, clean
            dx = net.aligned_reference(tiles[:, None], dt).squeeze(1) if v else tiles
            coarse, action, variance = dura_input(paths.dura, tiles)
            d0, d1 = dura_branch(paths.dura, tiles, coarse, action, variance)
            tensors = (tiles, coarse, action.kernel, action.main, action.image, variance, dx, d0, d1,
                       clean_flag.repeat_interleave(len(tiles) // len(y)))
            if reference is not None:
                dura_ref = gain_ref.unflatten(-1, (4,256)).gather(2, pick).reshape(-1, 256) if side == "lora" else shared
                tensors += (dura_ref,)
            dura.append(tuple(z.cpu() for z in tensors))
        print("PAWR_NATIVE_REFINE_CACHE", side, v, len(rows), flush=True)
    return tuple(tuple(torch.cat(z) for z in zip(*rows, strict=True)) for rows in (dura, gain))


def fidelity(value, desired):
    scale = q.eq.power(desired).clamp_min(1e-6).sqrt()
    sample = ((value-desired).abs() / scale[..., None]).square().mean()
    spectrum = torch.fft.fft(value, norm="ortho").abs()
    target = torch.fft.fft(desired, norm="ortho").abs()
    amplitude = ((spectrum-target) / scale[..., None]).square().mean()
    lag = (value[..., 1:] * value[..., :-1].conj() - desired[..., 1:] * desired[..., :-1].conj())
    shape = (lag.abs() / (scale[..., None].square() + 1e-6)).mean()
    return sample + .30 * amplitude + .08 * shape


def branch_loss(first, final, target, base_first, base_final, clean, *, early):
    final_loss = fidelity(final, target)
    intermediate = fidelity(first, target) if early else final_loss.new_zeros(())
    step = final-base_final
    # Penalize changes to the native output when the observed packet is already clean.
    weight = torch.where(clean, .65, .07).reshape(-1, *([1] * (step.ndim-1)))
    scale = target.abs().square().mean(-1, keepdim=True).clamp_min(1e-6)
    trust = (weight * step.abs().square() / scale).mean()
    if early:
        trust = trust + .5 * (weight * (first-base_first).abs().square() / scale).mean()
    return final_loss + .40 * intermediate + trust


def train(paths, adapted, data, side, *, objective=None, steps=STEPS, seed=SEED, lr=.0005, uses_reference=False,
          control=None):
    from experiments.pamf_r46_cuda_graph.program import StaticAction

    d, g = data
    innovation = paths.gain.core.innovation if hasattr(paths.gain, "tracker") else paths.gain.innovation
    scores = {}
    for key, model in adapted.items():
        path, version = key.split("_")
        source, count = (d, 48) if path == "dura" else (g, 12)
        rng = torch.Generator().manual_seed(seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
        seen = []
        for step in range(1, steps+1):
            ix = torch.randint(len(source[0]), (count,), generator=rng)
            items = tuple(v[ix].cuda() for v in source)
            reference_args = {}
            if uses_reference:
                reference_args["reference"] = items[-1]
                items = items[:-1]
            if path == "dura":
                y, coarse, kernel, main, image, variance, target, original_first, original_final, clean = items
                action = StaticAction(kernel, main, image)
                if control is not None:
                    with torch.no_grad():
                        original_first, original_final = dura_branch(paths.dura, y, coarse, action, variance,
                                                                     **{version: control[key]})
                first, final = dura_branch(paths.dura, y, coarse, action, variance, **{version: model})
            else:
                y, mid, target, original_first, original_final, clean = items
                if control is not None:
                    with torch.no_grad():
                        original_first, original_final = gain_branch(y, mid, innovation, **{version: control[key]})
                first, final = gain_branch(y, mid, innovation, **{version: model})
            if objective is None:
                loss = branch_loss(first, final, target, original_first, original_final, clean, early=version=="early")
            else:
                loss = objective(y, first, final, target, original_first, original_final, clean,
                                 early=version=="early", side=side, **reference_args)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
            if step in (1, 350, 700, 1050, steps):
                scalar = float(loss.detach())
                if not np.isfinite(scalar):
                    raise ValueError("Nonfinite branch objective")
                seen.append(scalar)
                print("PAWR_NATIVE_REFINE_FIT", side, key, step, scalar, flush=True)
        scores[key] = seen
    return scores


def candidates(y, ref, end, mid, support):
    width = y.shape[-1] // support.shape[-1]
    ref_block = ref.unflatten(-1, (-1, width))
    phase = ref_block / ref_block.abs().clamp_min(1e-7)
    level = q.eq.power(y).sqrt().clamp_min(1e-7)
    radius = DOSE * q.eq.power(y.unflatten(-1, (-1, width))).sqrt()
    directions = []
    for d_early, g_early in ((True, True), (True, False), (False, True), (False, False)):
        parts = []
        for branch, early in enumerate((d_early, g_early)):
            mode = 1 if early else 2
            last = mid if early else end
            before = y[:, None] if early else mid[:, (0, mode), branch]
            delta = q.stage.relative_stage(ref[:, None], before, last[:, (0, mode), branch], width, level[:, None])
            radial = (delta * phase[:, None].conj()).real * phase[:, None]
            parts.append(radial if branch == 0 else delta - radial)
        (d0, d1), (g0, g1) = (q.eq.unit_direction(v).unbind(1) for v in parts)
        directions.append(torch.stack((d0+g0, d1+g0, d0+g1, d1+g1, d1, g1), 1))
    delta = torch.stack(directions, 1)
    shifts = q.eq.unit_direction(delta) * radius[:, None, None, :, None]
    valid = (q.eq.power(delta).sqrt() > 1e-4).all(2).all(1)
    within = (shifts.abs() <= q.eq.AMP_CAP * ref_block[:, None, None].abs() + 1e-8).all(-1).all(2).all(1)
    common = support & valid & within
    writes = shifts * common[:, None, None, :, None]
    wave = ref[:, None, None] + writes.flatten(-2)
    actual = q.eq.power((wave-ref[:, None, None]).unflatten(-1,(-1,width))).sqrt()
    if ((actual-radius[:, None, None]*common[:, None, None]).abs()/level[:, None, None, None]).amax()>1e-6:
        raise ValueError("Unequal branch counterfactual write dose")
    return wave, common


def summarize(pane, threshold, clean_cut, side):
    hit, s, adoption, clean, shape = pane
    raw, ref, fixed = hit[:, :3].T
    native, early, late = hit[:, 3:9].unflatten(1,(3,2)).unbind(1)
    official = native[:, 0 if side == "wisig" else 1]
    arms = hit[:, 9:].unflatten(1, (len(FAMILIES), len(ARMS)))
    supported = s.any(1)
    every = torch.ones_like(ref)
    cmp = q.ratio.residual.fixed.robust.compare
    old = arms[:, :, 0].any(1)
    new = arms[:, :, 3].any(1)
    result = dict(count=len(hit), available=int(supported.sum()), windows=int(s.sum()), native=int(official.sum()),
        fixed=int(fixed.sum()), reference=int(ref.sum()), iq_error=shape.mean(0).tolist(),
        oracle_old=int((~ref&supported&old).sum()), oracle_new=int((~ref&supported&new).sum()),
        gained_oracle=int((~ref&supported&new&~old).sum()), lost_oracle=int((~ref&supported&old&~new).sum()),
        standalone={}, coverage={})
    for i, version in enumerate((early, late)):
        result["standalone"][NAMES[i]] = [dict(vs_own=cmp(version[:,j],native[:,j],every),
            vs_native=cmp(version[:,j],official,every),vs_pawr=cmp(version[:,j],fixed,every)) for j in (0,1)]
    for i, rate in enumerate(RATES):
        result["coverage"][str(rate)] = page = {}
        matched = q.stage.ranked_write(supported, adoption, rate)
        for cover, write in (("matched", matched), ("fixed", supported&(adoption>threshold[i]))):
            fallback = torch.where(clean>=clean_cut, raw, ref)
            choices = {}
            for family, values in zip(FAMILIES,arms.unbind(1),strict=True):
                base, dura, gain, both, d_only, g_only = values.T
                choices[family] = {
                    name: dict(vs_ref=cmp(correct,ref,write),vs_original=cmp(correct,base,write),
                               vs_native=cmp(torch.where(write,correct,fallback),official,every),
                               vs_pawr=cmp(torch.where(write,correct,fallback),fixed,every))
                    for name,correct in zip(ARMS,values.T,strict=True)
                }
                choices[family]["effects"] = dict(dura=cmp(both,gain,write),gain=cmp(both,dura,write),
                    vs_dura_only=cmp(both,d_only,write),vs_gain_only=cmp(both,g_only,write),
                    exclusive=int((write&~ref&both&~base&~dura&~gain&~d_only&~g_only).sum()))
            page[cover] = dict(writes=int(write.sum()), choices=choices)
    return result


@torch.no_grad()
def evaluate(project, side, state, adapted, reader, bank, rows, batch, threshold, clean_cut):
    clean = bank["clean"][rows.tolist()]
    labels = torch.cat([reader(x.cuda()).argmax(1) for x in clean.split(batch)])
    pa, amp, dose, limit = q.compact.teacher(project,side)
    results = []
    for v, packets in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        pieces = []
        for i in range(0,len(rows),batch):
            y = packets[i:i+batch].cuda()
            end, mid = traces(state[0], adapted, y)
            refs, _, _, _, support, a, cl = q.observe(y, lambda _: (end[:,0],mid[:,0]), *state[1:])
            ref = refs[:,1]
            waves, common = candidates(y,ref,end,mid,support)
            fixed = q.compact.forward(pa,amp,dose,limit,y)
            all_iq = torch.cat((torch.stack((y,ref,fixed),1),end.flatten(1,2),waves.flatten(1,2)),1)
            logits = q.study.classified(reader,all_iq,batch,q.dual.identity.CLASSES_PER_SIDE[side])
            hit = logits.argmax(2) == labels[i:i+len(y),None]
            target = clean[i:i+len(y)].cuda()
            target = net.aligned_reference(y[:,None],target).squeeze(1)
            err = q.eq.power(end-target[:,None,None])/q.eq.power(target).clamp_min(1e-7)[:,None,None]
            if not bool(err.isfinite().all() and logits.isfinite().all()):
                raise ValueError("Nonfinite held branch waveforms")
            pieces.append(tuple(z.cpu() for z in (hit,common,a[:,1],cl,err)))
        results.append(summarize(tuple(torch.cat(p) for p in zip(*pieces,strict=True)),threshold,clean_cut,side))
        print("PAWR_NATIVE_REFINE_HELD",side,v,len(rows),results[-1]["oracle_old"],results[-1]["oracle_new"],flush=True)
    return results


def run(project, side, out, batch):
    start = time.perf_counter()
    paths,parent = q.prior.source_parent(project,side)
    reader = q.dual.identity.reader(project,side)
    q.study.smoke(paths,parent,reader,side)
    state = (paths,parent,q.ratio.adoption.load_rank(project,side),q.ratio.residual.fixed.robust.frozen_raw(project,side),
             q.ratio.load_paths(project,side),q.m.frozen_gates(project,side),q.cg.cross.previous.cutoff(project,side))
    frozen = torch.load(project/"runs"/previous.audit.PARENT/side/"stage-selector.pt",map_location="cpu",weights_only=True)
    if frozen["side"] != side or tuple(frozen["names"]) != q.NAMES or frozen["dose"] != q.DOSE:
        raise ValueError("Expected own-side frozen write thresholds")
    threshold = frozen["threshold"][:,q.ADOPT.index("clean_opportunity")]
    clean_cut = frozen["clean_cut"][0]
    torch.manual_seed(SEED)
    adapted = models()
    with torch.no_grad():
        y = torch.randn(2,256 if side=="wisig" else 8192,device="cuda",dtype=torch.complex64)
        exact_end, exact_mid = paths(y)
        end, mid = traces(paths,adapted,y)
        torch.testing.assert_close(end, exact_end[:,None].expand_as(end), rtol=3e-5, atol=3e-6)
        torch.testing.assert_close(mid, exact_mid[:,None].expand_as(mid), rtol=3e-5, atol=3e-6)
        refs, _, _, _, support, *_ = q.observe(y, *state)
        waves, _ = candidates(y,refs[:,1],end,mid,support)
        if waves.shape!=(2,len(FAMILIES),len(ARMS),y.shape[-1]) or not bool(waves.isfinite().all()):
            raise ValueError("Invalid refined branch output in real-checkpoint smoke")
    print("PAWR_NATIVE_REFINE_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    bank,fit,held,panels = source_roles(project,side)
    loss = train(paths,adapted,fit_cache(project,side,paths,bank,fit,batch),side)
    adapted.eval().requires_grad_(False)
    counts = {k:sum(v.numel() for v in m.parameters()) for k,m in adapted.items()}
    q.compact.save(out/"native-branch-refine.pt",dict(side=side,model=adapted.state_dict(),doses=[DOSE],
        families=FAMILIES,arms=ARMS,threshold=threshold,raw_cut=clean_cut,counts=counts))
    records = [evaluate(project,side,state,adapted,reader,held,r,batch,threshold,clean_cut) for r in panels]
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,fit=len(fit),hold=[len(r) for r in panels],steps=STEPS,
        counts=counts,loss=loss,dose=DOSE,panel=records,elapsed_seconds=time.perf_counter()-start,
        claim="Source-only paired IQ branch training. Frozen head only grades source U. LoRa holds are diagnostic replays."))
    print("PAWR_NATIVE_REFINE_U_COMPLETE",side,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("root",type=Path)
    parser.add_argument("--batch",type=int,default=12)
    args = parser.parse_args()
    run(args.project,args.side,args.root/args.side,args.batch)
