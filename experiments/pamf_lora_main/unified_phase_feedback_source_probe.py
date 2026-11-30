"""Locate source recognition changes across the frozen unified restoration stages."""

import argparse
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import unified_phase_feedback_group as group
from experiments.pamf_lora_main import unified_phase_feedback_train as training
from experiments.pamf_lora_main.dura_real_gain_fit import as_complex
from experiments.pamf_lora_main.shared_practical_urban_run import complex_packet, source_teacher
from experiments.pamf_lora_main.w24_native_dura import source_pair


MODULE = 'experiments.pamf_lora_main.unified_phase_feedback_source_probe'
RUN = f'20261130-phase1-unified-phase-source-probe-s{training.SEED}-r01'
WIDTH = {'lora': 8192, 'wisig': 256}
BATCH = {'lora': 4, 'wisig': 32}
BRANCHES = ('fused', 'anchor', 'physical')
PRACTICAL = ('practical_high', 'practical_low_urban')
COUNT, GPU, CONFIDENCE = 128, 0, .95
SAMPLE_SEED, AUGMENTATION_SEED = training.SEED + 71, training.SEED + 73


def matched_counts(reference, direct, candidate, keep):
    raw = direct[keep] == reference[keep]
    restored = candidate[keep] == reference[keep]
    return dict(packets=len(raw), matches=int(restored.sum()),
                recovered=int((~raw & restored).sum()), lost=int((raw & ~restored).sum()))


def measure(models, teacher, clean, observed, batch, *, branches=BRANCHES):
    reference, confidence = [], []
    readouts = {'raw': []}
    readouts.update({variant + '/' + branch: [] for variant in models for branch in branches})
    errors = {key: [] for key in readouts}

    for offset in range(0, len(observed), batch):
        ref, values = clean[offset:offset + batch], observed[offset:offset + batch]
        ref_logits = teacher(ref)
        if not bool(ref_logits.isfinite().all()):
            raise FloatingPointError('Nonfinite clean reference logits')
        probability, decision = ref_logits.softmax(1).max(1)
        reference.append(np.asarray(decision.tolist(), dtype=np.int64))
        confidence.append(np.asarray(probability.tolist(), dtype=np.float32))
        power = ref.abs().square().mean(-1).clamp_min(1.e-8)

        def record(name, wave):
            logits = teacher(wave)
            error = (wave - ref).abs().square().mean(-1) / power
            if logits.shape != ref_logits.shape or not bool(logits.isfinite().all()) or not bool(error.isfinite().all()):
                raise FloatingPointError('Invalid source waveform or classifier output')
            readouts[name].append(np.asarray(logits.argmax(1).tolist(), dtype=np.int64))
            errors[name].append(np.asarray(error.tolist(), dtype=np.float32))

        record('raw', values)
        for variant, model in models.items():
            for branch, wave in zip(branches, model(values, return_branches=True), strict=True):
                record(variant + '/' + branch, wave)

    expected = np.concatenate(reference)
    direct = np.concatenate(readouts['raw'])
    kept = np.concatenate(confidence) >= CONFIDENCE
    all_packets = np.ones_like(kept)
    result = {}
    for name, samples in readouts.items():
        predicted = np.concatenate(samples)
        result[name] = dict(all=matched_counts(expected, direct, predicted, all_packets),
                            high_confidence=matched_counts(expected, direct, predicted, kept),
                            median_nmse=float(np.median(np.concatenate(errors[name]))))
    return result


def practical_observations(packets, indices, dataset, scene):
    from experiments.pamf_lora_main.lora_native_channel import native_full_view
    from experiments.pamf_restoration.data import corrupt_one

    if dataset == 'lora':
        return np.stack([native_full_view(row, scene, 'synthetic-source-u', int(index), RUN)
                         for row, index in zip(packets, indices, strict=True)])
    observations = []
    for row, index in zip(packets, indices, strict=True):
        iq = np.stack((row.real, row.imag)).astype(np.float32)
        _, impaired, _ = corrupt_one((int(index), iq, scene, f'source-u-{index}',
                                      'synthetic-source-u', RUN, AUGMENTATION_SEED))
        observations.append(complex_packet(impaired, WIDTH[dataset]))
    return np.stack(observations)


@torch.no_grad()
def worker(runtime, dataset):
    rt = read(runtime)
    project = Path(rt['project'])
    parent = read(project / 'releases' / (group.RUN + '-release') / 'runtime.json')
    if (rt['training_code_commit'] != parent['code_commit']
            or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPU)):
        raise ValueError('Wrong frozen restorer release or benchmark GPU')
    source, ids = training.source.source_data(rt, dataset)
    teacher = source_teacher(rt, dataset)
    models = {variant: training.load_frozen_model(project, dataset, variant, rt['training_code_commit'])
              for variant in training.VARIANTS}

    indices = np.random.default_rng(SAMPLE_SEED).choice(ids, COUNT, replace=False)
    packets = np.stack([complex_packet(source[int(index)], WIDTH[dataset]) for index in indices])
    signal = as_complex(packets)
    clean = signal / signal.abs().square().mean(-1, keepdim=True).sqrt().clamp_min(1.e-6)
    batch = BATCH[dataset]
    smoke = measure(models, teacher, clean[:batch], clean[:batch], batch)
    if smoke['raw']['all']['matches'] != batch:
        raise ValueError('Frozen source run failed the clean no-query smoke')
    print('UNIFIED_SOURCE_PROBE_SMOKE', dataset, 'PASS', flush=True)

    views = {'clean': measure(models, teacher, clean, clean, batch)}
    augmentation = torch.Generator(device=signal.device).manual_seed(AUGMENTATION_SEED)
    generic_clean, generic_observed = source_pair(signal, augmentation)[:2]
    views['generic'] = measure(models, teacher, generic_clean, generic_observed, batch)
    for scene in PRACTICAL:
        observed = as_complex(practical_observations(packets, indices, dataset, scene))
        views[scene] = measure(models, teacher, clean, observed, batch)
        print('UNIFIED_SOURCE_PROBE_VIEW', dataset, scene, COUNT, flush=True)

    root = Path(rt['run_root'])
    training.write_atomic(root / (dataset + '.json'), dict(
        status='COMPLETE', dataset=dataset, source_role='U_s', packets=COUNT, batch=batch, width=WIDTH[dataset],
        sampling_seed=SAMPLE_SEED, augmentation_seed=AUGMENTATION_SEED, confidence=CONFIDENCE,
        source_tx_reads=0, source_v_reads=0, target_reads=0, optimizer_steps=0, truth_read=False,
        training_code_commit=rt['training_code_commit'], views=views,
    ))


def dispatch(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected a fresh registered source-only root')
    if GPU not in training.eligible_gpus():
        raise ValueError(f'GPU {GPU} lacks the registered free memory')
    root.mkdir(exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(GPU), OMP_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
    state = root / 'state.json'
    for dataset in WIDTH:
        with (root / (dataset + '.log')).open('x', encoding='utf-8') as log:
            job = subprocess.Popen([sys.executable, '-u', '-m', MODULE, 'worker', str(runtime), dataset],
                                   env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            training.write_atomic(state, dict(status='RUNNING', dataset=dataset, worker=job.pid, gpu=GPU))
            code = job.wait()
        if code:
            training.write_atomic(state, dict(status='FAILED', dataset=dataset, exit_code=code))
            raise RuntimeError(f'{dataset} source diagnostic failed')
    training.write_atomic(state, dict(status='COMPLETE', datasets=list(WIDTH)))


def publish(repo, output, context, ssh_config, frozen_group):
    from experiments.pamf_lora_main.publish import release, release_commit

    ctx, parent = read(context), read(frozen_group)
    if parent['run_id'] != group.RUN:
        raise ValueError('The source probe uses the registered r02 models')
    rt = {key: ctx[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(repo),
              training_code_commit=parent['code']['commit'],
              release_root=str(project / 'releases' / (RUN + '-release')),
              run_root=str(project / 'runs' / RUN),
              external_releases=[str(project / 'releases' / (group.RUN + '-release'))])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker'):
        command = actions.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('dataset', choices=tuple(WIDTH))
    pub = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config', 'frozen-group'):
        pub.add_argument('--' + field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**args)
