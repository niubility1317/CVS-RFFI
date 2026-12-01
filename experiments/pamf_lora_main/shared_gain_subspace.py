"""Solve DURA's data term over bounded real gains on two spectral directions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
import os
from pathlib import Path, PurePosixPath
import subprocess
from time import perf_counter

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.evaluation import handle
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main import shared_retrain_pair as previous
from experiments.pamf_lora_main import shared_scratch_train as source
from experiments.pamf_lora_main.dura_real_gain_fit import (
    DEVICE, LORA_ACTION, LORA_GAIN, WISIG_CACHE, WISIG_PACKET, WISIG_PARENT,
    activate_wisig_archive, as_complex, lora_models, wisig_real_prior,
)
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.dura_real_gain_screen import load_gain, packet_scale
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main.shared_spectral_retention import REAL_GAIN_RUN
from experiments.pamf_restoration.models import complex_iq, pair


SEED = 2026113071
RUN = f'20261130-phase1-shared-real-gain-subspace-s{SEED}-r01'
MODULE = 'experiments.pamf_lora_main.shared_gain_subspace'
CONTROL = previous.run_id('innovation', 'formal')
TARGET_LORA = '20261122-phase1-lora-full-aligned-data-r01-release'
TARGET_WISIG = '20261123-phase1-wisig-r69-paired-main-m6-r01'
WISIG_F = '20261027-phase1-pamf-repl-shuffled-views-m16-r02'
WISIG_ROW = 'main_split-repl-shuffled_time-3view-s2026092701'
EXPOSURE = 'shared_exposed_complementarity_20261129/formal_exposure.json'
VIEWS = ('clean', 'practical_low_urban')
LORA_RX, LORA_START, COUNT = 'b200_2', 1400, 600
WISIG_RX, WISIG_BLIND = '1-1', 5600
ROWS = {'lora': (COUNT, 10, 16), 'wisig': (WISIG_BLIND, 6, 128)}
BANDS, CG_STEPS, MAX_RELATIVE_CHANGE = 16, 3, .125
COMPLETE = 'ALL_SCREEN_PREDICTIONS_FROZEN'


@dataclass(frozen=True)
class ScreenPanel:
    run_id: str
    method: str
    seed: int
    lora_rx: str
    lora_start: int
    exclude_wisig_runs: tuple[str, ...] = ()
    held_wisig_panels: tuple[str, ...] = ()
    wisig_rx: str = WISIG_RX
    wisig_blind: int = WISIG_BLIND
    comparisons: tuple[str, ...] = ()
    wisig_split: str = 'cross_rx'

    def __post_init__(self):
        if self.wisig_split not in ('cross_rx', 'cross_both'):
            raise ValueError('WiSig screen requires a registered Main test split')


PANEL = ScreenPanel(RUN, 'subspace_gain', SEED, LORA_RX, LORA_START)


def modes(dataset, panel=PANEL):
    dura = 'lora_r69_adapt' if dataset == 'lora' else 'dura_v1'
    return ('direct', 'r17', 'real_gain', dura, *panel.comparisons, panel.method)


def row_shape(dataset, panel=PANEL):
    _, classes, batch = ROWS[dataset]
    return COUNT if dataset == 'lora' else panel.wisig_blind, classes, batch


def gain_delta(observed, anchor, alternative, action, variance):
    """Fit real per-band coefficients to this observation with fixed MAP regularization."""
    width = min(1024, observed.shape[-1])
    residual = observed-action(anchor)
    back = action.adjoint(residual)
    correlation = (anchor * alternative.conj()).sum(-1, keepdim=True)
    phase = torch.where(correlation.abs() > 1e-12, correlation/correlation.abs().clamp_min(1e-12), 1.)
    directions = torch.stack((alternative*phase-anchor, back), 1)
    spectrum = torch.fft.fft(directions.unflatten(-1, (-1, width)), norm='ortho')
    spectrum = spectrum * torch.arange(width, device=observed.device).ne(0)
    basis = spectrum.unflatten(-1, (BANDS, width//BANDS))
    regularization = variance.reshape(len(observed), -1).mean(1, keepdim=True)/SCALE**2
    regularization = regularization.clamp_min(1e-6)
    diagonal = basis.abs().square().sum((2, 4)).clamp_min(1e-8)

    def synthesise(gain):
        change = (basis*gain[:, :, None, :, None]).sum(1).flatten(-2)
        return torch.fft.ifft(change, norm='ortho').flatten(-2)

    def adjoint(signal):
        values = torch.fft.fft(signal.unflatten(-1, (-1, width)), norm='ortho').unflatten(-1, (BANDS, width//BANDS))
        return (basis.conj()*values[:, None]).real.sum((2, 4))

    def dot(left, right):
        return (left*right).sum((1, 2), keepdim=True)

    error = adjoint(back)
    gain = torch.zeros_like(error)
    direction = error/diagonal
    numerator = dot(error, direction)
    for _ in range(CG_STEPS):
        waveform = synthesise(direction)
        normal = adjoint(action.adjoint(action(waveform)) + regularization*waveform)
        normal = normal + 1e-3*diagonal*direction
        step = numerator/dot(direction, normal).clamp_min(1e-20)
        gain = gain + step*direction
        error = error - step*normal
        conditioned = error/diagonal
        following = dot(error, conditioned)
        direction = conditioned + following/numerator.clamp_min(1e-20)*direction
        numerator = following

    change = synthesise(gain.clamp(0, 1))
    measured = action(change)
    descent = (residual*measured.conj()).real.sum(-1, keepdim=True)
    line = (descent/measured.abs().square().sum(-1, keepdim=True).clamp_min(1e-20)).clamp(0, 1)
    cap = (MAX_RELATIVE_CHANGE*packet_scale(anchor)/packet_scale(change)).clamp_max(1)
    return change*torch.minimum(line, cap)


def load_physics(project, dataset):
    if dataset == 'lora':
        from experiments.pamf_lora_main import w24_joint_pamf as joint
        from experiments.pamf_lora_main import w24_native_training as native

        _, _, gain = lora_models(project, waveform_only=True)
        fit = read(project/'runs'/LORA_GAIN/'frequency_inphase_native'/'fit-inputs.json')
        contract = joint.source_contract(Path(fit['source_root']))
        physical = native.dura_model(project/'runs'/LORA_ACTION, contract, DEVICE).eval().requires_grad_(False)

        def prepare(received):
            anchor = gain(received)
            scale = packet_scale(received)
            observed = received/scale
            incoming = pair(observed)
            coarse, action, variance = physical.estimate(incoming)
            other = complex_iq(physical.unroll(incoming, coarse, action, variance))
            return anchor, observed, other, action, variance, scale
    else:
        archive = project/'releases'/'20261125-phase1-wisig-native-fir-source-m4-r01-release'
        activate_wisig_archive(archive)
        from experiments.pamf_unrolled_restore.runtime import load_checkpoint

        path = project/'runs'/WISIG_PARENT/'unroll_unshared'/'native_map_prior'/'final.pt'
        physical, proof = load_checkpoint(path, DEVICE)
        if (proof['candidate'], proof['epoch'], proof['updates']) != ('unroll_unshared', 20, 4940):
            raise ValueError('Expected the original source-selected WiSig R17 checkpoint')
        physical.eval().requires_grad_(False)
        prior = wisig_real_prior(project)
        gain = load_gain(project/'runs'/REAL_GAIN_RUN, dataset, real=True)

        def prepare(received):
            restored, variance, action, _ = physical.training_outputs(pair(received))
            anchor = complex_iq(restored)
            scale = packet_scale(received)
            incoming, estimate, group_scale = prior(received/scale)
            other = ((estimate + gain(incoming, estimate))*group_scale).flatten(-2)*scale
            return anchor, received, other, action, variance, None
    return prepare


def load_restorer(project, dataset):
    prepare = load_physics(project, dataset)

    def restore(received):
        anchor, observed, other, action, variance, scale = prepare(received)
        if scale is None:
            return anchor + gain_delta(observed, anchor, other, action, variance)
        return anchor + scale*gain_delta(observed, anchor/scale, other, action, variance)
    return restore


def select_wisig(all_ids, excluded, seed=SEED, count=WISIG_BLIND, *, timing_prefix=1024):
    allowed = np.flatnonzero(~np.isin(all_ids, list(excluded)))
    # Exclude the earlier 1,024-position timing check as well as development IDs.
    allowed = allowed[allowed >= timing_prefix]
    return np.random.default_rng(seed).choice(allowed, count, replace=False)


def observations(project, dataset, panel=PANEL, *, lora_code=None):
    runs = project/'runs'
    controls = runs/CONTROL
    state = read(controls/'state.json')
    if state['status'] != 'ALL_FORMAL_PREDICTIONS_FROZEN' or state['target_truth_read'] is not False:
        raise ValueError('Expected frozen same-contract control predictions')
    if dataset == 'lora':
        from experiments.pamf_lora_main import w24_joint_pamf as joint

        target = project/'releases'/TARGET_LORA/'data'/'target'
        joint.target_contract(target)
        rx, start = panel.lora_rx, panel.lora_start
        selection = np.arange(start, start+COUNT)
        raw = joint.native(target, rx, 2000)[start:start+COUNT]
        folder = controls/'lora'/rx

        def observe(view):
            if view == 'clean':
                return raw
            if lora_code is not None:
                from experiments.pamf_lora_main.w24_native_full_channel import render_fast

                tasks = ((packet, view, rx, i, 'target') for i, packet in enumerate(raw, start=start))
                return render_fast(tasks, lora_code)
            with ThreadPoolExecutor(max_workers=4) as pool:
                return np.stack(list(pool.map(partial(joint.channel_job, view, rx), enumerate(raw, start=start))))

        return selection, selection, folder, observe

    cfg = read(runs/WISIG_F/'configs'/f'predict__{WISIG_ROW}.json')
    split = panel.wisig_split
    manifest, ids, offsets = handle(runs/TARGET_WISIG/'full_views'/split, cfg['classes'])
    folder = controls/'wisig'/split
    if (manifest['channel'] != 'full/post_sync/noeq' or not np.array_equal(
            np.load(folder/'ids.npy', allow_pickle=False), ids)):
        raise ValueError('WiSig observation and control orders differ')
    exposure = read(project/'local_artifacts'/EXPOSURE)
    excluded = set(exposure['wisig_cross_rx_ids'] if split=='cross_rx' else exposure.get('wisig_cross_both_ids', ()))
    for run_id in panel.exclude_wisig_runs:
        old = runs/run_id
        marker = read(old/'state.json')
        if marker.get('status') != COMPLETE or marker.get('target_truth_read') is not False:
            raise ValueError('Expected the fixed earlier pilot ID list')
        with np.load(old/'wisig'/'predictions.npz', allow_pickle=False) as prior:
            excluded.update(prior['ids'].tolist())
    for run_id in panel.held_wisig_panels:
        receiver_panel = read(runs/run_id/'panel.json')
        if receiver_panel['receiver'] != panel.wisig_rx or len(receiver_panel['physical_ids']) != receiver_panel['count']:
            raise ValueError('Expected a registered receiver-only panel for ID exclusion')
        excluded.update(receiver_panel['physical_ids'])
    selection = select_wisig(ids, excluded, panel.seed, panel.wisig_blind,
                             timing_prefix=1024 if split=='cross_rx' else 0)
    rows = selection if offsets is None else offsets[selection]

    def observe(view):
        path = Path(manifest['clean_ref']) if view == 'clean' else Path(manifest['observations_root'])/(view+'.npy')
        value = np.load(path, mmap_mode='r', allow_pickle=False)
        if value.shape[1:] != (2, 256) or value.dtype != np.float32:
            raise ValueError('Expected registered WiSig IQ')
        return value[rows]

    return ids[selection], selection, folder, observe


def validate_predictions(values, dataset, panel=PANEL):
    count, classes, _ = row_shape(dataset, panel)
    if (values.shape != (len(modes(dataset, panel)), count) or values.dtype != np.int16 or
            values.min() < 0 or values.max() >= classes):
        raise ValueError('Invalid class predictions or control coverage')


@torch.no_grad()
def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(rt['gpu']):
        raise ValueError('Expected the preregistered restoration worker')
    numerical_policy()
    project, root = Path(rt['project']), Path(rt['run_root'])
    input_source, source_indices = source.source_data(rt, dataset)
    teacher = source_teacher(rt, dataset)
    restore = load_restorer(project, dataset)
    predict_on_panel(rt, dataset, PANEL, restore, teacher, input_source[np.asarray(source_indices[:2])])


@torch.no_grad()
def predict_on_panel(rt, dataset, panel, restore, teacher, source_smoke, parameters=0, *,
                     lora_code=None, archived_comparisons=None):
    project, root = Path(rt['project']), Path(rt['run_root'])
    count, classes, batch = row_shape(dataset, panel)
    archived_rows = {} if archived_comparisons is None else archived_comparisons[2]
    if not set(archived_rows).issubset(panel.comparisons):
        raise ValueError('Archived readouts must be preregistered comparison rows')
    output_count = 1+len(panel.comparisons)-len(archived_rows)

    def decide(readout):
        received = as_complex(readout)
        final = restore(received)
        outputs = (final,) if isinstance(final, torch.Tensor) else final
        if len(outputs) != output_count or any(w.shape != received.shape or not w.is_complex() for w in outputs):
            raise ValueError('Expected a native waveform for every declared readout')
        logits = torch.stack([teacher(observed) for observed in (received, *outputs)])
        if (logits.shape != (1+output_count, len(received), classes) or
                not (torch.isfinite(torch.stack(outputs)).all() & torch.isfinite(logits).all())):
            raise ValueError('Expected finite native waveform and frozen default-head output')
        return np.asarray(logits.argmax(-1).cpu().tolist(), dtype=np.int16)

    smoke = decide(source_smoke)
    if smoke.shape != (1+output_count, 2):
        raise ValueError('Real-checkpoint source-only smoke did not close')
    print('SUBSPACE_REAL_CHECKPOINT_SOURCE_SMOKE', dataset, 'PASS', flush=True)

    ids, selection, control_folder, observe = observations(project, dataset, panel, lora_code=lora_code)
    if archived_comparisons is not None and not np.array_equal(ids, archived_comparisons[1]):
        raise ValueError('Candidate panel does not match the frozen archived observations')
    arrays, costs = {}, {}
    for view in VIEWS:
        inputs = observe(view)
        if len(inputs) != count:
            raise ValueError('Incomplete observed packet coverage')
        started = perf_counter()
        predictions = np.concatenate([decide(inputs[i:i+batch]) for i in range(0, count, batch)], axis=1)
        costs[view] = (perf_counter()-started)/count
        frozen = np.load(control_folder/(view+'.npy'), allow_pickle=False)[:, selection]
        if frozen.shape != (5, count) or frozen.dtype != np.int16 or frozen.min() < 0 or frozen.max() >= classes:
            raise ValueError('Invalid frozen same-packet controls')
        raw = predictions[0]
        if not np.array_equal(raw, frozen[0]):
            raise ValueError(f'{dataset}/{view}: raw default head differed on {int((raw != frozen[0]).sum())} packets')
        current = iter(predictions[1:-1])
        comparisons = tuple(archived_rows[mode][view] if mode in archived_rows else next(current)
                            for mode in panel.comparisons)
        arrays[view] = np.vstack((frozen[:4], *comparisons, predictions[-1]))
        validate_predictions(arrays[view], dataset, panel)
        print('SUBSPACE_SCREEN_PREDICTED', dataset, view, count, flush=True)

    out = root/dataset
    out.mkdir(exist_ok=False)
    with (out/'predictions.npz').open('xb') as file:
        np.savez(file, ids=ids, **arrays)
    marker = dict(status='PREDICTIONS_FROZEN', dataset=dataset, count=count,
                  modes=list(modes(dataset, panel)), views=list(VIEWS), controls_from=CONTROL, target_truth_read=False,
                  trainable_parameters=parameters, batch=batch, seconds_per_packet=costs,
                  peak_cuda_bytes=torch.cuda.max_memory_allocated())
    if dataset=='wisig':
        marker['wisig_split'] = panel.wisig_split
    if archived_comparisons is not None:
        marker['archived_comparisons'] = dict(run_id=archived_comparisons[0], modes=list(archived_rows))
    write(out/'frozen.json', marker)


def dispatch(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    gpu = rt['gpu']
    if rt['run_id'] != RUN or root != project/'runs'/RUN or gpu not in free_gpus():
        raise ValueError('Expected the registered unused output and available GPU')
    root.mkdir(exist_ok=False)
    state = dict(run_id=RUN, gpu=gpu, target_truth_read=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
    try:
        for dataset in ROWS:
            with (root/f'{dataset}.log').open('x', encoding='utf-8') as log:
                proc = subprocess.Popen([rt['python'], '-u', '-m', MODULE, 'worker', str(runtime), dataset],
                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                write(root/'state.json', dict(state, status='RUNNING', dataset=dataset, worker=proc.pid), exclusive=False)
                if proc.wait():
                    raise RuntimeError(f'{dataset} prediction worker failed')
        write(root/'state.json', dict(state, status=COMPLETE, datasets=list(ROWS), views=list(VIEWS)), exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(state, status='FAILED', error=str(error)), exclusive=False)
        raise


def publish(repo, output, context, ssh_config, gpu):
    from experiments.pamf_lora_main.publish import release, release_commit

    ctx = read(context)
    rt = {key: ctx[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    parents = (LORA_GAIN, LORA_ACTION, WISIG_PARENT, WISIG_CACHE, WISIG_PACKET, REAL_GAIN_RUN, CONTROL, TARGET_WISIG)
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(repo), gpu=gpu,
              release_root=str(releases/f'{RUN}-release'), run_root=str(runs/RUN),
              external_releases=[str(runs/name) for name in parents] + [str(releases/source.REFERENCE),
                  str(releases/TARGET_LORA), str(project/'local_artifacts'/EXPOSURE)])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('dispatch').add_argument('runtime', type=Path)
    entry = commands.add_parser('worker')
    entry.add_argument('runtime', type=Path)
    entry.add_argument('dataset', choices=tuple(ROWS))
    launch = commands.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        launch.add_argument('--'+field, type=Path, required=True)
    launch.add_argument('--gpu', type=int, required=True)
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[args.pop('command')](**args)


if __name__ == '__main__':
    main()
