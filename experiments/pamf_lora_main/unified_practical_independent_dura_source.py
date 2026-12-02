"""Fit fresh native recovery on receiver-balanced legal U and freeze seven-view V predictions."""

import argparse
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from experiments.pamf_lora_main import unified_practical_final_prior_source as previous
from experiments.pamf_lora_main.dura_real_gain_fit import WISIG_CACHE
from experiments.pamf_lora_main.shared_agreement_loss_run import teacher_kl
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_practical_independent_dura import NativeIndependentDura, WIDTHS
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261203-phase1-unified-practical-independent-dura-source-s2026123083-r01'
MODULE = 'experiments.pamf_lora_main.unified_practical_independent_dura_source'
STATUS = 'SOURCE_PRACTICAL_INDEPENDENT_DURA'
GPUS, BATCH = {'lora': 3, 'wisig': 7}, {'lora': 5, 'wisig': 20}
SEED, PRETRAIN, GUIDED = 2026123083, 600, 1400
STEPS, FIT_PER_RX, HELD_PER_RX = PRETRAIN + GUIDED, 1024, 128
READOUTS = ('independent_coarse', 'independent_full')
REUSED = previous.REUSED
MODES = (*REUSED, *READOUTS)
base, stage, lag, route, read, write = previous.base, previous.stage, previous.lag, previous.route, previous.read, previous.write
window = route.joint.window_screen


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the registered independent Practical experiment')
    return rt, project, root


def source_receivers(project, side, ids):
    if side == 'lora':
        root = lag.parent.gain.validation.lora_source(project)
        with np.load(root/'U_s_metadata.npz', allow_pickle=False) as meta:
            if 'y' in meta.files or not np.array_equal(ids, np.arange(len(meta['ids']))):
                raise ValueError('Expected the blind native LoRa U source metadata')
            return meta['rx_i']
    root = project/'runs'/WISIG_CACHE/'cache'/'train'
    roles = np.load(root/'roles.npy', mmap_mode='r', allow_pickle=False)
    if not np.all(roles[ids] == 'U_s'):
        raise ValueError('Proposed WiSig packets are outside the blind U role')
    return np.load(root/'rx.npy', mmap_mode='r', allow_pickle=False)[ids]


def partition(ids, receivers, expected):
    if receivers.shape != ids.shape or tuple(np.unique(receivers)) != expected:
        raise ValueError('Expected the five registered source U receivers')
    rng = np.random.default_rng(SEED+1)
    picks = [rng.choice(ids[receivers == key], FIT_PER_RX+HELD_PER_RX, replace=False) for key in expected]
    fit = np.concatenate([group[:FIT_PER_RX] for group in picks])
    held = np.concatenate([group[FIT_PER_RX:] for group in picks])
    fit_position = np.tile(np.arange(FIT_PER_RX), len(expected))
    held_position = np.tile(np.arange(HELD_PER_RX), len(expected))
    positions = np.concatenate((fit_position, held_position))
    scenes = positions % 6
    hard = np.where(positions//6 % 2 == 0, 2, 5)
    hard = np.where(hard == scenes, 7-hard, hard)
    return np.concatenate((fit, held)), np.stack((scenes, hard))


def prepare_data(source, ids, assignments, side, spawn):
    physical = route.joint.source_io.packet_arrays(source, ids, side)
    groups = [(view, np.flatnonzero(indices == index), scene)
              for view, indices in enumerate(assignments) for index, scene in enumerate(stage.VIEWS[1:])
              if np.any(indices == index)]
    batches = [(physical[rows], ids[rows], scene) for _, rows, scene in groups]
    simulated = window.simulate_batches(batches, side, spawn)
    received = np.empty((len(assignments), *physical.shape), dtype=physical.dtype)
    for (view, rows, _), signal in zip(groups, simulated, strict=True):
        received[view, rows] = signal
    return route.joint.source_io.unit_iq(physical), torch.stack(tuple(route.joint.as_complex(x) for x in received))


def validate_complex(raw, device=None, shape=None):
    if raw.dtype != torch.complex64 or raw.ndim != 2 or raw.shape[-1] not in (8192,256) or not len(raw):
        raise ValueError('Expected a native complex source packet batch')
    if (device is not None and raw.device != device) or (shape is not None and tuple(raw.shape) != shape):
        raise ValueError('Unexpected device or captured native source shape')


@torch.no_grad()
def prepare_guidance(project, side, clean, observed, teacher):
    fixed = route.load_model(project, side, 'cuda')
    anchor = stage.matched.stage.load_anchor(project, side)
    batch = stage.BATCH[side]
    logits = torch.cat([teacher(x) for x in clean.split(batch)])
    confidence, label = logits.softmax(-1).max(-1)

    def run_reference(raw):
        if anchor == 1:
            endpoint, _ = fixed.packet(raw, static_band=True)
            return endpoint, endpoint.isfinite().all()
        endpoint, _, valid = fixed.physical.solve(raw, reuse_innovation=True)
        return endpoint, valid

    def checked_reference(raw):
        endpoint, valid = graph(raw)
        if not bool(valid):
            raise FloatingPointError('Nonfinite lawful source reconstruction target')
        return endpoint

    graph = GraphCache(run_reference, validator=validate_complex)
    refs = torch.stack(tuple(torch.cat([checked_reference(x) for x in values.split(batch)]) for values in observed))
    baseline = torch.stack(tuple(torch.cat([teacher(x) for x in values.split(batch)]) for values in refs))
    matched = (baseline.argmax(-1) == label) | (confidence[None, :] < .80)
    return logits, refs, matched, baseline.argmax(-1)


def pick_batch(rng, batch):
    starts = np.arange(5) * FIT_PER_RX
    packets = np.concatenate([start+rng.choice(FIT_PER_RX, batch//5, replace=False) for start in starts])
    order = rng.permutation(packets)
    return 2*order + rng.integers(0, 2, size=batch)


def phase_fit(value, target):
    phase = (value * target.conj()).mean(-1, keepdim=True)
    phase = torch.where(phase.abs()>1.e-8, phase/phase.abs().clamp_min(1.e-8), 1.).detach()
    scale = rms(target).clamp_min(.05)
    return ((value-phase*target)/scale).abs().square().mean()


def spectral_fit(value, target):
    scale = rms(target).clamp_min(.05)
    spectra = [torch.fft.fft((wave/scale).unflatten(-1,(8,-1)), norm='ortho').abs().log1p()
               for wave in (value,target)]
    return F.smooth_l1_loss(*spectra)


def objective(model, teacher, clean, observed, references, target_logits, retain, rows, *, guided):
    position, observation = rows.div(2, rounding_mode='floor'), rows.remainder(2)
    y, x = observed[observation, position], clean[position]
    strong = references[observation, position]
    desired = torch.where(retain[observation, position, None], strong, x)
    quiet_rows = position[::4]
    quiet = clean[quiet_rows]
    n = len(position)
    result = model.restore(torch.cat((y, quiet)))
    restored, preserved = result.restored[:n], result.restored[n:]
    wave = phase_fit(restored, desired) + .30*phase_fit(result.coarse[:n], desired)
    wave = wave + .15*phase_fit(result.first[:n], desired) + .10*spectral_fit(result.spectral[:n], desired)
    spectrum = spectral_fit(restored, desired)
    identity = ((preserved-quiet)/rms(quiet)).abs().square().mean()
    clean_with_identity = torch.cat((x, quiet)) / result.scale
    residual = result.observed - result.action(clean_with_identity)
    observed_mse = residual.abs().square().mean(-1, keepdim=True)
    variance = F.smooth_l1_loss(result.variance.log(), observed_mse.detach().clamp_min(1.e-5).log())
    loss = .50*wave + .25*spectrum + .10*observed_mse.mean() + .018*variance + 1.2*identity
    if guided:
        logits = teacher(result.restored)
        loss = loss + teacher_kl(target_logits[position], logits[:n]) + .50*teacher_kl(target_logits[quiet_rows], logits[n:])
    return loss


@torch.no_grad()
def source_smoke(model, side, source, teacher, clean_logits):
    packet = source[:stage.BATCH[side]]
    native = packet if side == 'lora' else pair(packet)
    wave = model(native)
    if wave.dtype != native.dtype or wave.shape != native.shape:
        raise ValueError('Unexpected independent native input/output')
    torch.testing.assert_close(wave, native, rtol=1.e-5, atol=5.e-6)
    if not bool(clean_logits.isfinite().all() & teacher(packet).isfinite().all()):
        raise FloatingPointError('Invalid source-only teacher or smoke IQ')
    print('INDEPENDENT_DURA_SOURCE_SMOKE', side, 'PASS', flush=True)


@torch.no_grad()
def heldout(model, observed, teacher, targets, before, side):
    n = 5*FIT_PER_RX
    result = {'repaired':0,'harmed':0,'correct':0}
    truth = targets[n:].argmax(-1)
    for view, raw in enumerate(observed[:, n:]):
        prediction = torch.cat([teacher(model.restore(chunk).restored).argmax(-1) for chunk in raw.split(stage.BATCH[side])])
        reference = before[view, n:] == truth
        correct = prediction == truth
        result['repaired'] += int((correct & ~reference).sum())
        result['harmed'] += int((~correct & reference).sum())
        result['correct'] += int(correct.sum())
    return result


def proof(side, code):
    return dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=code, seed=SEED,
                steps=STEPS, pretrain_steps=PRETRAIN, guided_steps=GUIDED, widths=list(WIDTHS),
                source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0,
                source_waveforms_distilled=True, restoration_initialization='fresh_all_layers', native_smoke=True,
                fit_packets=5*FIT_PER_RX, held_packets=5*HELD_PER_RX)


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected physical GPU for the independent source worker')
    base.numerical_policy()
    torch.manual_seed(SEED)
    source, ids, spawn = window.source_with_spawn_path(rt, side)
    expected = (0,1,2,3,4) if side == 'lora' else (1,3,4,6,8)
    receiver = source_receivers(project, side, ids)
    selected, assignments = partition(np.asarray(ids), receiver, expected)
    folder = root/side
    with (folder/'source-selection.npz').open('xb') as stream:
        np.savez(stream, rows=selected, practical_views=assignments, fit_packets=5*FIT_PER_RX)
    time0 = time.monotonic()
    clean, observed = prepare_data(source, selected, assignments, side, spawn)
    torch.cuda.synchronize()
    samples_seconds = time.monotonic()-time0
    teacher = route.joint.source_teacher(rt, side)
    targets, refs, retain, old_preds = prepare_guidance(project, side, clean, observed, teacher)
    model = NativeIndependentDura().cuda()
    source_smoke(model, side, observed[0], teacher, targets)
    torch.cuda.synchronize()
    guidance_seconds = time.monotonic()-time0-samples_seconds
    phases = {}
    for name, count, lr in (('paired_waveform',PRETRAIN,.0007), ('frozen_teacher',GUIDED,.0004)):
        start = time.monotonic()
        guided = name == 'frozen_teacher'
        def loss(rows):
            return objective(model, teacher, clean, observed, refs, targets, retain, rows, guided=guided)
        route.joint.optimizer.train_steps(model, loss, clean.device, size=10*FIT_PER_RX, batch=BATCH[side],
            steps=count, seed=SEED+int(guided), lr=lr, label=name, dataset=side, sample_indices=pick_batch)
        torch.cuda.synchronize()
        phases[name] = time.monotonic()-start
    model.eval().requires_grad_(False)
    diagnostics = heldout(model, observed, teacher, targets, old_preds, side)
    frozen_info = dict(proof(side, rt['code_commit']), source_pair_counts=np.bincount(assignments[:, :5*FIT_PER_RX].ravel(),minlength=6).tolist(),
        fit_receiver_counts={str(key):FIT_PER_RX for key in expected}, simulation_seconds=samples_seconds,
        guidance_seconds=guidance_seconds, optimization_seconds=phases, holdout=diagnostics,
        parameters=sum(p.numel() for p in model.parameters()), peak_cuda_bytes=torch.cuda.max_memory_allocated())
    with (folder/'model.pt').open('xb') as stream:
        torch.save(dict(proof=frozen_info, state_dict=model.state_dict()), stream)
    write(folder/'fit.json', frozen_info)
    print('INDEPENDENT_DURA_WEIGHTS_FROZEN',side,flush=True)

    def waves(raw):
        state = model.restore(raw)
        return state.coarse, state.restored

    graph = GraphCache(waves, validator=validate_complex)
    with torch.no_grad():
        batch = observed[0, :stage.BATCH[side]]
        native = batch if side=='lora' else pair(batch)
        a, b = graph(batch)
        for cached,eager in zip((a,b),waves(batch),strict=True):
            torch.testing.assert_close(cached,eager,rtol=1.e-5,atol=1.e-6)
        native_restore = model(native)
        torch.testing.assert_close(native_restore if side=='lora' else complex_iq(native_restore),b,rtol=1.e-5,atol=1.e-6)
    print('INDEPENDENT_DURA_NATIVE_REPLAY', side, 'PASS', flush=True)
    del clean, observed, refs, targets, retain, old_preds
    controls = previous.combined_controls(project, side)
    base.predict_cached(rt, project, folder, side, SimpleNamespace(readouts=lambda raw, *_: graph(raw)),
        teacher, controls, REUSED, READOUTS, reference_run=previous.previous.RUN, case_log='INDEPENDENT_DURA_CASE')


def frozen(root, side, code):
    folder = root/side
    f = read(folder/'fit.json')
    if any(f.get(k) != v for k,v in proof(side,code).items()):
        raise ValueError('Expected the fresh, source-only independent checkpoint')
    if not (folder/'source-selection.npz').is_file() or set(f['fit_receiver_counts'].values()) != {FIT_PER_RX}:
        raise ValueError('Missing source physical selection or receiver coverage')
    return stage.matched.frozen(root, side, code, modes=MODES, steps=STEPS, cases=stage.VIEWS, count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    base.write_scores(rt, project, root, STATUS, frozen, MODES, READOUTS, REUSED)


def dispatch(runtime):
    base.dispatch_run(runtime, spec, RUN, MODULE, STATUS, frozen, READOUTS, gpus=GPUS)


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('dispatch','worker','score'):
        command = sub.add_parser(name)
        command.add_argument('runtime')
        if name=='worker':
            command.add_argument('side',choices=tuple(GPUS))
    args = parser.parse_args(argv)
    {'dispatch':dispatch,'worker':worker,'score':score}[args.command](
        args.runtime,*([args.side] if args.command=='worker' else []))


if __name__ == '__main__':
    main()
