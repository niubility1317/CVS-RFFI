"""Probe frozen Innovation R17 on generic simulated source-U pairs."""

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main.w24_native_dura import capture_scale, source_pair


MODULE = 'experiments.pamf_lora_main.shared_source_action_diagnostic'
ROWS = {'lora': (4, 8192, 10), 'wisig': (16, 256, 6)}
MODES = ('anchor', 'student', 'student_known_action', 'anchor_plus_quarter_student_residual')
RUN = '20261130-phase1-shared-source-action-diagnostic-s2026113091-r01'
DATA_SEED, SIM_SEED = 2026113091, 2026113092
COUNT = 128
CONFIDENCE = .95
VARIANCE_FLOOR = 1e-8


def identity_like(action):
    impulse = torch.zeros_like(action.kernel)
    impulse[:, 0] = 1
    return Action(impulse, torch.ones_like(action.main), torch.zeros_like(action.image))


def nominal_low_snr(clean, half_variance):
    # source_pair scales its counterfactual clean and noise by the same measured RMS.
    power = clean.abs().square().mean(-1)
    return (power > 2 * VARIANCE_FLOOR) & (2 * half_variance >= power)


def restore_with_known_action(model, observed, action, half_variance):
    # The solver normalizes its received tensor again, so apply that scalar to noise.
    internal_variance = (half_variance / capture_scale(observed).squeeze(-1).square()).clamp_min(VARIANCE_FLOOR)
    with patch.object(model.estimator, 'forward', return_value=(action, internal_variance)):
        return model(observed)


def logits_for_paths(observed, action, half_variance, expert, model, teacher):
    anchor, student = expert(observed), model(observed)
    known = restore_with_known_action(model, observed, action, half_variance)
    quarter = anchor + .25 * (student - anchor)
    return torch.stack([teacher(iq) for iq in (anchor, student, known, quarter)], dim=1)


def summarize(logits, labels, eligible, stratum):
    # Correct means agreement with the confident clean teacher pseudo-label.
    mask = eligible & stratum
    count, total = int(mask.sum()), int(stratum.sum())
    valid_logits, valid_labels = logits[mask], labels[mask]
    one_hot = torch.nn.functional.one_hot(valid_labels, logits.shape[-1]).bool()[:, None, :]
    correct_logits = valid_logits.gather(2, valid_labels[:, None, None].expand(-1, len(MODES), 1)).squeeze(2)
    margins = correct_logits - valid_logits.masked_fill(one_hot, -torch.inf).max(2).values
    hits = valid_logits.argmax(2) == valid_labels[:, None]
    anchor_hits = hits[:, 0]
    results = {}
    for i, mode in enumerate(MODES):
        predicted_hits = hits[:, i]
        repaired = int((predicted_hits & ~anchor_hits).sum())
        harmed = int((~predicted_hits & anchor_hits).sum())
        correct = int(predicted_hits.sum())
        results[mode] = dict(pseudo_label_correct=correct, paired_repaired=repaired,
                             paired_harmed=harmed, paired_net=repaired-harmed,
                             pseudo_label_accuracy_percent=100*correct/count if count else None,
                             mean_pseudo_label_logit_margin=float(margins[:, i].mean()) if count else None)
    return dict(source_packets=total, pseudo_eligible=count,
                pseudo_coverage_percent=100*count/total if total else None, results=results)


@torch.no_grad()
def worker(runtime, dataset):
    from experiments.pamf_lora_main import shared_distilled_train as training
    from experiments.pamf_lora_main import shared_r17_pair_formal as formal
    from experiments.pamf_lora_main import shared_r17_replacement_train as replacement
    from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex

    rt = read(runtime)
    with formal.scope('innovation'):
        context = replacement.training_settings('innovation') if dataset == 'wisig' else nullcontext()
        with context:
            source, ids, expert, teacher = training.setup_training(rt, dataset)
        project = Path(rt['project'])
        model = formal.load_candidate(project, dataset)
        checkpoint_dir = formal.checkpoint_folder(project, dataset)
        proof = read(checkpoint_dir/'fit.json')

    batch, length, classes = ROWS[dataset]
    choice = np.random.default_rng(DATA_SEED).choice(ids, COUNT, replace=False)
    generator = torch.Generator(device=DEVICE).manual_seed(SIM_SEED)
    clean_values, distorted_values, clean_labels, eligible, hard = [], [], [], [], []
    for start in range(0, COUNT, batch):
        raw = as_complex(source[choice[start:start+batch]])
        if raw.shape != (batch, length) or not torch.isfinite(raw).all():
            raise ValueError('Expected a finite source-U IQ batch under the registered contract')
        paired_clean, observed, action, variance = source_pair(raw, generator)
        clean = raw / capture_scale(raw)
        clean_logits = teacher(clean)
        identity = identity_like(action)
        clean_paths = logits_for_paths(clean, identity, torch.full_like(variance, VARIANCE_FLOOR),
                                       expert, model, teacher)
        distorted_paths = logits_for_paths(observed, action, variance, expert, model, teacher)
        if (clean_logits.shape != (batch, classes) or
                any(value.shape != (batch, len(MODES), classes) for value in (clean_paths, distorted_paths)) or
                not all(torch.isfinite(value).all() for value in (clean_logits, clean_paths, distorted_paths))):
            raise ValueError('Expected finite frozen default-head logits for every paired path')
        confidence, label = clean_logits.softmax(-1).max(-1)
        clean_labels.append(label.cpu())
        eligible.append((confidence >= CONFIDENCE).cpu())
        hard.append(nominal_low_snr(paired_clean, variance).cpu())
        clean_values.append(clean_paths.cpu())
        distorted_values.append(distorted_paths.cpu())
        if start in (0, COUNT // 2):
            print('SOURCE_ACTION_DIAGNOSTIC_PROGRESS', dataset, start+batch, COUNT, flush=True)

    labels, mask = torch.cat(clean_labels), torch.cat(eligible)
    values = dict(
        status='COMPLETE', dataset=dataset, source_only=True, truth_read=False, tx_truth_read=False,
        source_validation_read=False, target_read=False, trained_parameters=0,
        restoration_teacher=proof['restoration_teacher'], recognizer_teacher=proof['teacher'],
        checkpoint_run=checkpoint_dir.parent.name, checkpoint_seed=proof['seed'],
        source_pool_packets=len(ids), sampled_source_packets=COUNT, source_batch=batch,
        data_seed=DATA_SEED, simulation_seed=SIM_SEED, pseudo_confidence_threshold=CONFIDENCE,
        nominal_low_snr_cutoff_db=0,
        nominal_snr_reference='simulator pre-action clean power / total complex noise variance',
        clean_observation='source IQ normalized by its own RMS, without additional simulated noise',
        gpu=torch.cuda.get_device_name(),
        clean=summarize(torch.cat(clean_values), labels, mask, torch.ones_like(mask)),
        simulated_low_snr=summarize(torch.cat(distorted_values), labels, mask, torch.cat(hard)),
    )
    write(Path(rt['run_root'])/(dataset+'.json'), values)
    print('SOURCE_ACTION_DIAGNOSTIC_COMPLETE', dataset, flush=True)


def dispatch(runtime):
    from experiments.pamf_lora_main.dura_real_gain_run import free_gpus

    rt = read(runtime)
    gpu = rt['gpu']
    if rt['run_id'] != RUN or type(gpu) is not int or gpu < 0:
        raise ValueError('Expected the registered source diagnostic run and GPU')
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        if gpu not in free_gpus():
            raise RuntimeError('The registered GPU lacks the required free memory')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
                   OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
        for dataset in ROWS:
            with (root/(dataset+'.log')).open('x', encoding='utf-8') as log:
                job = subprocess.Popen([rt['python'], '-u', '-m', MODULE, 'worker', str(runtime), dataset],
                                       env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                write(root/'state.json', dict(status='RUNNING', dataset=dataset, worker=job.pid, gpu=gpu,
                                             truth_read=False), exclusive=False)
                if job.wait():
                    raise RuntimeError(f'{dataset} source diagnostic worker failed')
        write(root/'state.json', dict(status='COMPLETE', gpu=gpu, truth_read=False, source_only=True),
              exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error), truth_read=False), exclusive=False)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('dispatch').add_argument('runtime', type=Path)
    child = actions.add_parser('worker')
    child.add_argument('runtime', type=Path)
    child.add_argument('dataset', choices=tuple(ROWS))
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker}[args.pop('action')](**args)
