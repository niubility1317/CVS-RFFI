"""Screen one shared identity-anchored restorer with source-only training and fixed pairs."""

import argparse
from functools import partial
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, tensor
from experiments.pamf_lora_main import unified_phase_feedback_source_probe as probe
from experiments.pamf_lora_main import unified_phase_feedback_train as training
from experiments.pamf_lora_main.data import VIEWS
from experiments.pamf_lora_main.dura_real_gain_fit import as_complex
from experiments.pamf_lora_main.shared_practical_pairs_run import teacher_kl
from experiments.pamf_lora_main.shared_practical_urban_run import complex_packet, source_teacher
from experiments.pamf_lora_main.unified_input_restorer import UnifiedInputRestorer, bounded_physical_output


MODULE = 'experiments.pamf_lora_main.unified_input_restorer_screen'
RUN = '20261130-phase1-unified-input-measurement-source-s2026113151-r01'
BASELINE = '20261130-phase1-unified-input-projected-map-source-s2026113151-r01'
BASELINE_COMMIT = '8ca59f1489a4de191945a9328f2e2eee4c5cdb1b'
SEED, STEPS, FIT_COUNT, SCREEN_COUNT = 2026113151, 400, 256, 128
GPUS = {'lora': 3, 'wisig': 5}
PHYSICAL_KL = (.5, .25)
MEASUREMENT_WEIGHT = (.5, .25)


def prior_diagnostic_ids(ids):
    return np.random.default_rng(probe.SAMPLE_SEED).choice(ids, probe.COUNT, replace=False)


def partition(ids):
    previous = prior_diagnostic_ids(ids)
    eligible = ids[~np.isin(ids, previous)]
    chosen = np.random.default_rng(SEED + 1).choice(eligible, FIT_COUNT + SCREEN_COUNT, replace=False)
    return chosen[:FIT_COUNT], chosen[FIT_COUNT:]


def fresh_screen(ids, fit, previous_screen, *additional, seed=SEED + 4):
    excluded = np.concatenate((prior_diagnostic_ids(ids), fit, previous_screen, *additional))
    unused = ids[~np.isin(ids, excluded)]
    return np.random.default_rng(seed).choice(unused, SCREEN_COUNT, replace=False)


def measurement_screen_ids(ids, fit, first):
    second = fresh_screen(ids, fit, first)
    third = fresh_screen(ids, fit, first, second, seed=SEED + 5)
    earlier = np.concatenate((prior_diagnostic_ids(ids), fit, first, second, third))
    remaining = ids[~np.isin(ids, earlier)]
    first_selector = np.random.default_rng(2026113163).choice(remaining, 384, replace=False)
    remaining = remaining[~np.isin(remaining, first_selector)]
    second_selector = np.random.default_rng(2026113178).choice(remaining, 896, replace=False)
    return fresh_screen(ids, fit, first, second, third, first_selector, second_selector, seed=SEED + 6)


def packet_arrays(source, ids, dataset):
    return np.stack([complex_packet(source[int(index)], probe.WIDTH[dataset]) for index in ids])


def unit_iq(packets):
    raw = as_complex(packets)
    return raw / raw.abs().square().mean(-1, keepdim=True).clamp_min(1.e-12).sqrt()


def fit_pool(packets, ids, dataset):
    observed = np.empty_like(packets)
    for offset, scene in enumerate(VIEWS[1:]):
        part = slice(offset, None, len(VIEWS) - 1)
        observed[part] = probe.practical_observations(packets[part], ids[part], dataset, scene)
    return unit_iq(packets), as_complex(observed)


def acceptance(views):
    def delta(view):
        row = views[view]['input_anchored/fused']['all']
        return row['recovered'] - row['lost']

    return (delta('practical_low_urban') >= 3 and delta('practical_high') >= 0 and delta('clean') >= -1)


def load_screen_reference(project, dataset, device):
    root = project / 'runs' / BASELINE / dataset
    proof = read(root / 'fit.json')
    required = dict(status='SOURCE_FROZEN', dataset=dataset, code_commit=BASELINE_COMMIT, seed=SEED,
                    steps=STEPS, batch=training.BATCH[dataset], fit_source_u=FIT_COUNT,
                    architecture=UnifiedInputRestorer.__name__, soft_clean_teacher=True, F_trained=False,
                    bounded_physical_teacher_weights=list(PHYSICAL_KL), project_map_steps=True,
                    source_tx_reads=0, source_v_reads=0, target_reads=0)
    if any(proof.get(key) != expected for key, expected in required.items()):
        raise ValueError('Expected the matched frozen source-only reference')
    checkpoint = torch.load(root / 'model.pt', map_location=device, weights_only=True)
    if checkpoint['proof'] != proof:
        raise ValueError('Reference checkpoint and source proof disagree')
    model = UnifiedInputRestorer(project_map_steps=True).to(device).eval().requires_grad_(False)
    model.load_state_dict(checkpoint['model'], strict=True)
    return model


def with_bounded_physical(model, values, *, return_branches):
    if not return_branches:
        return model(values)
    fused, amplitude, physical = model(values, return_branches=True)
    return fused, amplitude, bounded_physical_output(values, physical)


def measurement_fit(predicted, observed):
    power = observed.abs().square().mean(-1).clamp_min(1.e-8)
    return (predicted - observed).abs().square().mean(-1) / power


@torch.no_grad()
def measurement_screen(models, clean, observed, batch):
    stats = {}
    for name, model in models.items():
        errors = torch.cat([measurement_fit(model.predict_observation(values, ref), values)
                            for ref, values in zip(clean.split(batch), observed.split(batch), strict=True)])
        if not bool(errors.isfinite().all()):
            raise FloatingPointError('Nonfinite held-out source measurement fit')
        stats[name] = float(torch.quantile(errors, .5))
    return stats


def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the registered source-only train and screen worker')
    job_started = time.monotonic()
    source, ids = training.source.source_data(rt, dataset)
    ids = np.asarray(ids)
    fit_ids, previous_screen = partition(ids)
    screen_ids = measurement_screen_ids(ids, fit_ids, previous_screen)
    teacher = source_teacher(rt, dataset)
    train_packets = packet_arrays(source, fit_ids, dataset)
    clean, observed = fit_pool(train_packets, fit_ids, dataset)

    batch = training.BATCH[dataset]
    with torch.no_grad():
        clean_logits = torch.cat([teacher(part) for part in clean.split(batch)])
    torch.manual_seed(SEED)
    model = UnifiedInputRestorer(project_map_steps=True).to(clean.device).train()
    rng = np.random.default_rng(SEED + 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.e-4, weight_decay=1.e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=3.e-5)
    started = time.monotonic()
    for step in range(1, STEPS + 1):
        indices = rng.choice(FIT_COUNT, batch, replace=False).astype(np.int64, copy=False)
        ix = tensor(indices, clean.device)
        ref, values, target = clean[ix], observed[ix], clean_logits[ix]
        power = ref.abs().square().mean(-1).clamp_min(1.e-8)
        optimizer.zero_grad(set_to_none=True)
        output, _, physics, predicted_measurement = model(values, measurement_reference=ref)
        preserved, _, clean_physics, predicted_clean = model(ref, measurement_reference=ref)
        physical_output = bounded_physical_output(values, physics)
        physical_clean = bounded_physical_output(ref, clean_physics)
        logits = teacher(torch.cat((output, preserved, physical_output, physical_clean))).split(batch)
        output_logits, preserved_logits, physical_logits, physical_clean_logits = logits
        fit = teacher_kl(target, output_logits) + .5 * teacher_kl(target, preserved_logits)
        physical_fit = (PHYSICAL_KL[0] * teacher_kl(target, physical_logits)
                        + PHYSICAL_KL[1] * teacher_kl(target, physical_clean_logits))
        measurement_loss = (MEASUREMENT_WEIGHT[0] * measurement_fit(predicted_measurement, values).mean()
                            + MEASUREMENT_WEIGHT[1] * measurement_fit(predicted_clean, ref).mean())
        loss = (fit + physical_fit + measurement_loss + .1 * training.squared_error(output, ref, power)
                + 1.5 * training.squared_error(preserved, ref, power)
                + .05 * training.squared_error(physics, ref, power))
        if not bool(loss.isfinite()):
            raise FloatingPointError('Source-only loss is nonfinite')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if step == 1:
            gain_grad = model.spectral_gain[-1].weight.grad
            physical_grad = model.prior.out.weight.grad
            action_grad = model.estimator.global_head.weight.grad
            if not all(gradient is not None and bool(gradient.abs().amax() > 0)
                       for gradient in (gain_grad, physical_grad, action_grad)):
                raise FloatingPointError('Both recovery routes and the action estimator require a source gradient')
            print('UNIFIED_INPUT_REAL_SOURCE_SMOKE', dataset, 'PASS', flush=True)
        optimizer.step()
        schedule.step()
        if step == 1 or step % 50 == 0:
            print('UNIFIED_INPUT_SOURCE_STEP', dataset, step, float(loss.detach()), flush=True)

    torch.cuda.synchronize()
    root = Path(rt['run_root']) / dataset
    proof = dict(status='SOURCE_FROZEN', dataset=dataset, architecture=UnifiedInputRestorer.__name__,
                 code_commit=rt['code_commit'], seed=SEED, steps=STEPS, batch=batch,
                 fit_source_u=FIT_COUNT, disjoint_screen_source_u=SCREEN_COUNT,
                 bounded_physical_teacher_weights=list(PHYSICAL_KL),
                 project_map_steps=True, measurement_fit_weights=list(MEASUREMENT_WEIGHT),
                 soft_clean_teacher=True, F_trained=False, source_tx_reads=0, source_v_reads=0, target_reads=0,
                 parameters=sum(p.numel() for p in model.parameters()), peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                 setup_seconds=started - job_started, training_seconds=time.monotonic() - started)
    model.eval().requires_grad_(False)
    with (root / 'model.pt').open('xb') as f:
        torch.save(dict(proof=proof, model=model.state_dict()), f)
    training.write_atomic(root / 'fit.json', proof)

    screen_started = time.monotonic()
    screen_packets = packet_arrays(source, screen_ids, dataset)
    screen_clean = unit_iq(screen_packets)
    project = Path(rt['project'])
    reference = load_screen_reference(project, dataset, clean.device)
    paired_models = {'input_anchored': model, 'reference': reference}
    model_dict = {
        'input_anchored': partial(with_bounded_physical, model),
        'reference': partial(with_bounded_physical, reference),
    }
    with torch.no_grad():
        views = {'clean': probe.measure(model_dict, teacher, screen_clean, screen_clean, batch)}
        measurement = {'clean': measurement_screen(paired_models, screen_clean, screen_clean, batch)}
        for view in probe.PRACTICAL:
            screen_input = as_complex(probe.practical_observations(screen_packets, screen_ids, dataset, view))
            views[view] = probe.measure(model_dict, teacher, screen_clean, screen_input, batch)
            measurement[view] = measurement_screen(paired_models, screen_clean, screen_input, batch)
    result = dict(status='SOURCE_SCREENED', dataset=dataset, packets=SCREEN_COUNT, source_role='U_s',
                  training_commit=rt['code_commit'], source_tx_reads=0, source_v_reads=0, target_reads=0,
                  observable='agreement with the same clean frozen default head',
                  reference_run_id=BASELINE, reference_commit=BASELINE_COMMIT, physical_diagnostic='bounded',
                  project_map_steps=True, measurement_nmse=measurement,
                  passes=acceptance(views), screen_seconds=time.monotonic() - screen_started, views=views)
    training.write_atomic(root / 'screen.json', result)
    print('UNIFIED_INPUT_SOURCE_SCREENED', dataset, result['passes'], flush=True)


def dispatch(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected an immutable input-anchor source-only root')
    if not set(GPUS.values()) <= training.eligible_gpus():
        raise ValueError('A registered GPU lacks the free memory for the short source run')
    root.mkdir(exist_ok=False)
    jobs = {}
    for dataset, gpu in GPUS.items():
        folder = root / dataset
        folder.mkdir()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
                   OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
        with (folder / 'worker.log').open('x', encoding='utf-8') as log:
            jobs[dataset] = subprocess.Popen([sys.executable, '-u', '-m', MODULE, 'worker', str(runtime), dataset],
                                             env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    state = root / 'state.json'
    training.write_atomic(state, dict(status='RUNNING', workers={key: job.pid for key, job in jobs.items()}))
    exit_codes = {dataset: job.wait() for dataset, job in jobs.items()}
    if any(exit_codes.values()):
        training.write_atomic(state, dict(status='FAILED', exit_codes=exit_codes))
        raise RuntimeError('At least one source-only worker failed')
    results = {dataset: read(root / dataset / 'screen.json') for dataset in GPUS}
    if any(row['status'] != 'SOURCE_SCREENED' for row in results.values()):
        raise ValueError('Source screen files are incomplete')
    training.write_atomic(state, dict(status='COMPLETE', source_screen_pass=all(row['passes'] for row in results.values())))


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit

    ctx = read(context)
    rt = {key: ctx[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(repo),
              release_root=str(project / 'releases' / (RUN + '-release')), run_root=str(project / 'runs' / RUN),
              external_releases=[str(project / 'runs' / BASELINE / data / 'model.pt') for data in GPUS])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker'):
        command = actions.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('dataset', choices=tuple(GPUS))
    command = actions.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        command.add_argument('--' + name, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**args)
