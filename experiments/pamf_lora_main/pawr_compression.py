"""Train and compare compressed PAWR-Net in isolated source domains."""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import packet_same_domain_dual as dual
from . import pawr_compression_models as compact


TEACHER_RUN = '20261210-phase1-same-domain-dual-branch-lora-wisig-s2026121151-r02'
SEED = 2026121171
NAMES = ('native_baseline', 'pawr_net', *compact.MODES)
EXPECTED_PARAMS = {'wisig': 632995, 'lora': 640931}
GAIN_STEPS, DURA_STEPS, HEAD_STEPS = 1280, 1440, 400


def teacher(project, side):
    path = project / 'runs' / TEACHER_RUN / side / 'models'
    result = dual.restore_model(project, side, path, 'heads_only')
    if compact.parameter_count(*result[:3]) != EXPECTED_PARAMS[side]:
        raise ValueError('Unexpected PAWR-Net teacher parameter count')
    return result


def forward(model, amp, dose, cutoff, y):
    f, base, proposals, _ = dual.candidate_data(model, y)
    return dual.decision(amp, dose, f, base, proposals, y, cutoff)[0]


def source(project, side):
    path = project / 'runs' / dual.previous.old.U_RUN[side] / 'legal-source-pairs.pt'
    bank = torch.load(str(path), map_location='cpu', mmap=True, weights_only=True)
    ids = bank['physical_u_rows']
    if len(set(ids)) != len(ids):
        raise ValueError('Source physical IDs must be unique')
    g = bank['source_group_rows']
    return bank, *dual.previous.partitions(np.asarray(g.tolist() if torch.is_tensor(g) else g), side)


@torch.no_grad()
def source_cache(model, amp, dose, cutoff, bank, rows, batch):
    packed = {k: [] for k in ('gain_mid', 'gain', 'dura_mid', 'dura', 'error', 'final')}
    ids = rows.tolist()
    for view in ('clean', 'left', 'right'):
        for y in bank[view][ids].split(batch):
            y = y.cuda()
            g_mid, g, d_mid, d, err = compact.waves(model.side, model.gain, model.dura, y)
            mid, base, alt = (d_mid, d, g) if model.side == 'wisig' else (g_mid, g, d)
            f, b, p = dual.net.geometry((y, mid, base, alt, err))
            p = dual.net.physical_actions(dual.net.signed_actions(p), y, b, 'gain_project')
            final, *_ = dual.decision(amp, dose, f, b, p, y, cutoff)
            for key, z in zip(packed, (g_mid, g, d_mid, d, err, final), strict=True):
                if not bool(z.isfinite().all()):
                    raise ValueError('Nonfinite IQ from the frozen PAWR-Net teacher')
                packed[key].append(z.cpu())
    return {k: torch.cat(v) for k, v in packed.items()}


def training_signals(bank, rows):
    ids = rows.tolist()
    x = bank['clean'][ids]
    y = torch.cat((x, bank['left'][ids], bank['right'][ids]))
    return y, x, len(ids)


def sample(signal, cache, batch, fields):
    y, x, n = signal
    ids = torch.randint(len(y), (batch,)).tolist()
    clean = torch.tensor(ids, device='cuda:0') < n
    return y[ids].cuda(), x[[i % n for i in ids]].cuda(), clean, tuple(cache[f][ids].cuda() for f in fields)


def gain_pair(gain, side, y):
    return gain(y) if side == 'wisig' else dual.lora_gain(gain, y)[:2]


def student_dura(dura, model, y):
    if model.side == 'wisig':
        return dura(y)
    raw = y.unflatten(-1, (8, 1024))
    with torch.no_grad():
        z, rot, *_ = model.gain.tracker.track(torch.stack((raw.real, raw.imag), 2))
        rms = dual.energy(z).clamp_min(1e-8).sqrt()[..., None]
        z = z / rms
    mid, final, error = dura(z.reshape(-1, 256))
    mid = dual.complex_from_frames(y, mid.reshape_as(z) - z, rot, rms)
    final = dual.complex_from_frames(y, final.reshape_as(z) - z, rot, rms)
    error = (error.reshape_as(z) * rot * rms).flatten(-2)
    return mid, final, error


def save(path, payload):
    with path.open('xb') as out:
        torch.save(payload, out)


def optimize_branch(student, model, signal, cache, batch, kind, out):
    is_gain = kind == 'gain'
    steps = GAIN_STEPS if is_gain else DURA_STEPS
    keys = ('gain_mid', 'gain') if is_gain else ('dura_mid', 'dura', 'error')
    student.requires_grad_(True)
    if is_gain and model.side == 'lora':
        student.tracker.requires_grad_(False)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=.00025, weight_decay=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.000025)
    for step in range(1, steps + 1):
        y, x, clean, wanted = sample(signal, cache, batch, keys)
        actual = gain_pair(student, model.side, y) if is_gain else student_dura(student, model, y)
        loss = compact.branch_loss(kind, actual, wanted, y, x, clean)
        grad = dual.step_update(loss, opt, params)
        opt.step()
        sched.step()
        if step == 1 or step % 160 == 0 or step == steps:
            print('PAWR_BRANCH', model.side, kind, step, steps, float(loss.detach()), float(grad), flush=True)
    student.requires_grad_(False)
    save(out/f'{kind}.pt', dict(side=model.side, steps=steps, state=student.state_dict()))


def candidate_branches(mode, model, gain, dura):
    return compact.Branches(model.side, gain if mode in ('gain32', 'both') else model.gain,
                            dura if mode in ('dura_student', 'both') else model.dura)


def optimize_heads(model, amp, dose, cutoff, bank, cal, signal, cache, batch, mode, out):
    amp = copy.deepcopy(amp).requires_grad_(True)
    dose = copy.deepcopy(dose).requires_grad_(True)
    params = list(amp.parameters()) + list(dose.parameters())
    opt = torch.optim.AdamW(params, lr=.0001, weight_decay=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, HEAD_STEPS, eta_min=.00001)
    for step in range(1, HEAD_STEPS + 1):
        y, x, clean, (target,) = sample(signal, cache, batch, ('final',))
        with torch.no_grad():
            f, base, p, _ = dual.candidate_data(model, y)
        restored, direction, safe, evidence = dual.decision(amp, dose, f, base, p, y, cutoff,
                                                            differentiable=True)
        with torch.no_grad():
            dose_target = dual.dose_target(f, base, direction.detach(), safe, evidence.detach(), y, x, clean)
            base_flat = base.flatten(-2)
        # Match the teacher's packet-level correction separately from branch IQ errors.
        mimic = compact.fit_error(restored, target, base_flat, y)
        keep = dual.energy(restored - y) / dual.energy(y).clamp_min(1e-8)
        align = dual.net.aligned_reference(base, x).flatten(-2)
        wave = dual.energy(restored - align) / (dual.energy(y - align) + .02 * dual.energy(y) + 1e-8)
        shape = torch.where(clean, .8 * keep, wave).mean()
        amp_loss = dual.net.objective(amp, f, base, p, x, y, clean[:, None], 'gain_project')
        dose_loss = dual.ladder.dose_loss(dose, dose_target, dual.MODE)
        loss = shape + .12 * amp_loss + .15 * dose_loss + .35 * mimic
        grad = dual.step_update(loss, opt, params)
        opt.step()
        sched.step()
        if step in (1, 160, 320, HEAD_STEPS):
            print('PAWR_HEADS', model.side, mode, step, float(loss.detach()), float(grad), flush=True)
    threshold, _, usage = dual.thresholds(model, amp, dose, bank, cal, batch)
    save(out/f'{mode}.pt', dict(side=model.side, mode=mode, steps=HEAD_STEPS,
         amplitude=amp.state_dict(), dose=dose.state_dict(), threshold=threshold.cpu().tolist()))
    print('PAWR_FROZEN', model.side, mode, compact.parameter_count(model, amp, dose), usage, flush=True)


def fit(project, side, out, batch):
    torch.manual_seed(SEED)
    model, amp, dose, cutoff = teacher(project, side)
    gain = compact.narrow_gain(model.gain, side).eval()
    dura = compact.DuraStudent().cuda().eval()
    probe = torch.randn(2, 256 if side == 'wisig' else 8192, dtype=torch.complex64, device='cuda:0')
    with torch.no_grad():
        student = candidate_branches('both', model, gain, dura)
        for m in (model, student):
            if not bool(forward(m, amp, dose, cutoff, probe).isfinite().all()):
                raise ValueError('No-query real-checkpoint smoke failed')
    print('PAWR_NO_QUERY_SMOKE', side, flush=True)
    bank, rows, cal = source(project, side)
    cache = source_cache(model, amp, dose, cutoff, bank, rows, batch)
    signal = training_signals(bank, rows)
    print('PAWR_SOURCE_IQ_CACHE', side, len(rows), len(cal), flush=True)
    optimize_branch(gain, model, signal, cache, batch, 'gain', out/'models')
    optimize_branch(dura, model, signal, cache, batch, 'dura', out/'models')
    for mode in compact.MODES:
        student = candidate_branches(mode, model, gain, dura)
        optimize_heads(student, amp, dose, cutoff, bank, cal, signal, cache, batch, mode, out/'models')


def weights(path, side, field, value):
    d = torch.load(path, weights_only=True, map_location='cpu')
    if d['side'] != side or (field is not None and d[field] != value):
        raise ValueError('Student checkpoint data domain or arm mismatch')
    return d


def load_all(project, side, root):
    model, amp, dose, threshold = teacher(project, side)
    gain = compact.narrow_gain(model.gain, side).eval().requires_grad_(False)
    dura = compact.DuraStudent().cuda().eval().requires_grad_(False)
    gain.load_state_dict(weights(root/'gain.pt', side, 'steps', GAIN_STEPS)['state'], strict=True)
    dura.load_state_dict(weights(root/'dura.pt', side, 'steps', DURA_STEPS)['state'], strict=True)
    yield 'pawr_net', model, amp, dose, threshold
    for mode in compact.MODES:
        d = weights(root/f'{mode}.pt', side, 'mode', mode)
        amp, dose = copy.deepcopy(amp), copy.deepcopy(dose)
        amp.load_state_dict(d['amplitude'], strict=True)
        dose.load_state_dict(d['dose'], strict=True)
        t = torch.tensor(d['threshold'], device='cuda:0')
        if t.shape != threshold.shape or not bool(t.isfinite().all()):
            raise ValueError('Bad calibrated student cutoff')
        yield mode, candidate_branches(mode, model, gain, dura), amp, dose, t


def original_panel(project, side, panel):
    src, ids, rx, day, _ = dual.retained_panel(project, side, panel)
    old = project/'runs'/TEACHER_RUN/side/f'panel{panel}'/'predictions.npz'
    saved = dual.bench.load_npz(old)
    if (str(saved['side']) != side or int(saved['panel']) != panel or
            tuple(saved['modes']) != dual.NAMES or tuple(saved['views']) != dual.bench.SCENES or
            saved['predictions'].shape != (7, len(dual.NAMES), len(ids)) or
            any(not np.array_equal(saved[k], v) for k, v in zip(('ids','rx','day'), (ids,rx,day), strict=True))):
        raise ValueError('Source panel does not match the PAWR-Net fixed cohort')
    return src, ids, rx, day, saved['predictions'][:, [0, dual.NAMES.index('heads_only')]]


@torch.no_grad()
def predict(project, side, root, batch, *, loader=load_all, names=NAMES):
    candidates = tuple(loader(project, side, root/'models'))
    f = dual.identity.reader(project, side)
    for panel in (0, 1):
        src, ids, rx, day, original = original_panel(project, side, panel)
        predictions = []
        replay_agreement = []
        for i, scene in enumerate(dual.bench.SCENES):
            payload = dual.bench.load_npz(src/f'{scene}.npz')
            if (str(payload['side']) != side or str(payload['scene']) != scene or
                    any(not np.array_equal(payload[k], v) for k, v in zip(('ids','rx','day'), (ids,rx,day), strict=True))):
                raise ValueError('Source panel inputs changed')
            rows = []
            for start in range(0, len(ids), batch):
                y = dual.io.arr_tensor(payload['raw'][start:start+batch], 'cuda:0')
                logits = [f(forward(*m[1:], y)) for m in candidates]
                if not all(l.shape == (len(y), dual.identity.CLASSES_PER_SIDE[side]) and
                           bool(l.isfinite().all()) for l in logits):
                    raise ValueError('Source prediction lost or nonfinite')
                rows.append(np.asarray([l.argmax(1).tolist() for l in logits], dtype=np.int16))
            fresh = np.concatenate(rows, axis=1)
            replay = int((fresh[0] != original[i, 1]).sum())
            if replay:
                raise ValueError(f'Frozen PAWR-Net replay changed on {side}/{panel}/{scene}: {replay}')
            replay_agreement.append(replay)
            predictions.append(np.concatenate((original[i], fresh[1:]), axis=0))
            print('PAWR_PREDICTED', side, panel, scene, len(ids), replay, flush=True)
        dual.bench.save_npz(root/f'panel{panel}.npz', side=side, panel=panel, ids=ids, rx=rx, day=day,
                           views=dual.bench.SCENES, modes=names, predictions=np.stack(predictions),
                           replay_disagreements=np.asarray(replay_agreement))
        print('PAWR_PREDICTIONS_FROZEN', side, panel, flush=True)

@torch.no_grad()
def cost(model, amp, dose, cutoff, y):
    total = 0

    def count(layer, inputs, output):
        nonlocal total
        inp = inputs[0]
        if isinstance(layer, (nn.Conv1d, nn.Conv2d)):
            total += output.numel() * layer.weight[0].numel()
        elif isinstance(layer, nn.Linear):
            total += output.numel() * layer.in_features
        elif isinstance(layer, nn.MultiheadAttention):
            batch, length, width = inp.shape
            total += batch * (4 * length * width * width + 2 * length * length * width)

    hooks = [layer.register_forward_hook(count)
             for root in (model, amp, dose) for layer in root.modules()
             if isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.Linear, nn.MultiheadAttention))]
    try:
        forward(model, amp, dose, cutoff, y)
    finally:
        for hook in hooks:
            hook.remove()
    return int(total)


@torch.no_grad()
def timing(project, side, root, *, loader=load_all):
    candidates = tuple(loader(project, side, root/'models'))
    bank, _, cal = source(project, side)
    probes = bank['left'][cal[:8].tolist()].cuda().split(1)
    ns = {k[0]: [] for k in candidates}
    for i in range(80):
        y = probes[i % len(probes)]
        pivot = i % len(candidates)
        for name, model, amp, dose, cutoff in candidates[pivot:] + candidates[:pivot]:
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            forward(model, amp, dose, cutoff, y)
            torch.cuda.synchronize()
            elapsed = time.perf_counter_ns() - start
            if i >= 20:
                ns[name].append(elapsed / 1e6)
    report = {}
    for name, model, amp, dose, cutoff in candidates:
        report[name] = dict(parameters=compact.parameter_count(model, amp, dose),
                            conv_linear_attention_macs=cost(model, amp, dose, cutoff, probes[0]),
                            cg_steps_per_packet=getattr(model.dura, 'cg_per_window', 4) * (1 if side == 'wisig' else 32),
                            p50_ms=float(np.median(ns[name])), p95_ms=float(np.percentile(ns[name], 95)),
                            samples=len(ns[name]))
    dual.bench.write_json(root/'timing.json', dict(device=torch.cuda.get_device_name(0),
                         timing='FP32 batch 1 warmed alternating wall time with CUDA synchronization, recovery only',
                         macs='Executed dense convolution, linear and attention MACs; other operators excluded',
                         results=report))
    print('PAWR_TIMING_COMPLETE', side, flush=True)


def score(project, side, root, *, names=NAMES):
    cohorts = []
    for panel in (0, 1):
        _, ids, rx, day, original = original_panel(project, side, panel)
        a = dual.bench.load_npz(root/f'panel{panel}.npz')
        p = a['predictions']
        if (str(a['side']) != side or int(a['panel']) != panel or
                tuple(a['modes']) != names or tuple(a['views']) != dual.bench.SCENES or
                not np.array_equal(p[:, :2], original) or
                p.shape != (7, len(names), len(ids)) or p.min() < 0 or
                p.max() >= dual.identity.CLASSES_PER_SIDE[side] or
                any(not np.array_equal(a[k], v) for k, v in zip(('ids','rx','day'), (ids,rx,day), strict=True))):
            raise ValueError('Two complete and original source panels must freeze before scoring')
        cohorts.append((ids, rx, p, a['replay_disagreements']))
    if np.intersect1d(cohorts[0][0], cohorts[1][0]).size:
        raise ValueError('Source cohorts overlap')
    matched = [p == dual.identity.source_truth(project, side, ids, rx)[None, None, :]
               for ids, rx, p, _ in cohorts]

    def summary(a, rx):
        mask = np.ones_like(a[1:, 0])
        stats = dual.packet.pair_summary
        return {name: dict(correct=a[:, i].sum(-1).tolist(),
                           native=stats(a[1:, i], a[1:, 0], mask, rx),
                           pawr=stats(a[1:, i], a[1:, 1], mask, rx),
                           low_urban=stats(a[-1:, i], a[-1:, 1], mask[-1:], rx))
                for i, name in enumerate(names)}

    merged = np.concatenate(matched, axis=-1)
    rx = np.concatenate([v[1] for v in cohorts])
    dual.bench.write_json(root/'combined.json', dict(side=side, n=len(rx), views=dual.bench.SCENES,
        baseline=dual.packet.BASELINES[side], replay_disagreements=np.stack([v[3] for v in cohorts]).tolist(),
        panels=[summary(a, v[1]) for a, v in zip(matched, cohorts, strict=True)],
        results=summary(merged, rx)))
    print('PAWR_INDEPENDENT_TRUTH_LAST', side, len(rx), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('fit', 'predict', 'timing', 'score'))
    p.add_argument('side', choices=('wisig', 'lora'))
    p.add_argument('project', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--batch', type=int, default=32)
    a = p.parse_args()
    if a.stage in ('fit', 'predict'):
        globals()[a.stage](a.project, a.side, a.out, a.batch)
    elif a.stage == 'timing':
        timing(a.project, a.side, a.out)
    else:
        score(a.project, a.side, a.out)


if __name__ == '__main__':
    main()
