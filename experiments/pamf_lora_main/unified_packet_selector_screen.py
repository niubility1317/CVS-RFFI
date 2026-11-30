"""Measure available repairs and learn a source-only shared output selector."""

import argparse
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read, tensor
from experiments.pamf_lora_main import unified_input_restorer_screen as prior
from experiments.pamf_lora_main import unified_phase_feedback_source_probe as probe
from experiments.pamf_lora_main import unified_phase_feedback_train as training
from experiments.pamf_lora_main.dura_real_gain_fit import as_complex
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main.unified_input_restorer import UnifiedInputRestorer
from experiments.pamf_lora_main.unified_packet_selector import (
    ADVANTAGE, ROUTES, UnifiedPacketSelector, choose_route, packet_features,
)


MODULE = 'experiments.pamf_lora_main.unified_packet_selector_screen'
RUN = '20261130-phase1-unified-input-selector-source-s2026113162-r01'
BACKBONE = prior.RUN
BACKBONE_COMMIT = '8ca59f1489a4de191945a9328f2e2eee4c5cdb1b'
SEED, STEPS, BATCH = 2026113162, 400, 32
FIT, SCREEN = 256, 128
SCENES = ('clean', *probe.PRACTICAL)
GPUS = prior.GPUS


def partition(ids):
    fitted, first = prior.partition(ids)
    second = prior.fresh_screen(ids, fitted, first)
    third = prior.fresh_screen(ids, fitted, first, second, seed=prior.SEED + 5)
    prior_ids = np.concatenate((prior.prior_diagnostic_ids(ids), fitted, first, second, third))
    allowed = ids[~np.isin(ids, prior_ids)]
    sample = np.random.default_rng(SEED + 1).choice(allowed, FIT + SCREEN, replace=False)
    return sample[:FIT], sample[FIT:]


def load_backbone(project, dataset, device):
    folder = project / 'runs' / BACKBONE / dataset
    proof = read(folder / 'fit.json')
    required = dict(status='SOURCE_FROZEN', dataset=dataset, code_commit=BACKBONE_COMMIT,
                    architecture=UnifiedInputRestorer.__name__, steps=400, parameters=1692985,
                    project_map_steps=True, source_tx_reads=0, source_v_reads=0, target_reads=0)
    if any(proof.get(key) != value for key, value in required.items()):
        raise ValueError('Expected the matched frozen MAP restoration backbone')
    state = torch.load(folder / 'model.pt', map_location=device, weights_only=True)
    if state['proof'] != proof:
        raise ValueError('Source backbone state and fit proof disagree')
    backbone = UnifiedInputRestorer(project_map_steps=True).to(device)
    backbone.load_state_dict(state['model'], strict=True)
    return backbone.eval().requires_grad_(False)


@torch.no_grad()
def profile(selector, teacher, clean, observation, batch):
    features, clean_labels, labels = [], [], []
    for start in range(0, len(clean), batch):
        ref = clean[start:start + batch]
        options = selector.options(observation[start:start + batch])
        row_features = packet_features(options)
        reference = teacher(ref)
        prediction = torch.stack([teacher(wave) for wave in options.unbind(dim=1)], dim=1)
        if not all(bool(x.isfinite().all()) for x in (row_features, reference, prediction)):
            raise FloatingPointError('Nonfinite source classification or route features')
        features.append(row_features)
        clean_labels.append(reference.argmax(1))
        labels.append(prediction.argmax(2))
    return torch.cat(features), torch.cat(clean_labels), torch.cat(labels)


def utility(reference, predictions):
    correct = predictions == reference[:, None]
    return correct[:, 1:].float() - correct[:, :1].float()


def counts(raw, candidate):
    return dict(matches=int(candidate.sum()), recovered=int((~raw & candidate).sum()),
                lost=int((raw & ~candidate).sum()))


@torch.no_grad()
def evaluate(selector, profile_result):
    features, reference, predictions = profile_result
    correct = predictions == reference[:, None]
    raw = correct[:, 0]
    choices = choose_route(selector.ranker(features))
    chosen = correct.gather(1, choices.unsqueeze(1)).squeeze(1)
    return dict(raw=counts(raw, raw), selected=counts(raw, chosen), oracle=counts(raw, correct.any(1)),
                candidates={name: counts(raw, column) for name, column in zip(ROUTES, correct.unbind(1), strict=True)},
                route_counts={name: int((choices == index).sum()) for index, name in enumerate(ROUTES)})


def accepts(results):
    def net(view):
        row = results[view]['selected']
        return row['recovered'] - row['lost']
    return net('clean') >= -1 and net('practical_high') >= 0 and net('practical_low_urban') >= 3


def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the exact registered source worker and GPU')
    started = time.monotonic()
    source, ids = training.source.source_data(rt, dataset)
    fit, screen = partition(np.asarray(ids))
    clean_packets = prior.packet_arrays(source, fit, dataset)
    clean = prior.unit_iq(clean_packets)
    teacher = source_teacher(rt, dataset)
    torch.manual_seed(SEED)
    backbone = load_backbone(Path(rt['project']), dataset, clean.device)
    selector = UnifiedPacketSelector(backbone).to(clean.device)
    batch = probe.BATCH[dataset]

    smoke = profile(selector, teacher, clean[:batch], clean[:batch], batch)
    if not bool((choose_route(selector.ranker(smoke[0])) == 0).all()):
        raise ValueError('Fresh selector must use direct IQ for the real source smoke')
    print('UNIFIED_SELECTOR_REAL_SOURCE_SMOKE', dataset, 'PASS', flush=True)
    fit_views = []
    for view in SCENES:
        observation = clean if view == 'clean' else as_complex(
            probe.practical_observations(clean_packets, fit, dataset, view))
        fit_views.append(profile(selector, teacher, clean, observation, batch))
    features = torch.cat([row[0] for row in fit_views])
    targets = torch.cat([utility(row[1], row[2]) for row in fit_views])
    optimizer = torch.optim.AdamW(selector.ranker.parameters(), lr=1.e-3, weight_decay=1.e-4)
    rng = np.random.default_rng(SEED + 2)
    setup_done = time.monotonic()
    for step in range(1, STEPS + 1):
        row = rng.choice(len(features), BATCH, replace=False).astype(np.int64, copy=False)
        index = tensor(row, clean.device)
        target = targets[index]
        predicted = selector.ranker(features[index])
        loss = ((1 + target.abs()) * F.smooth_l1_loss(predicted, target, reduction='none')).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(selector.ranker.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    torch.cuda.synchronize()
    fit_done = time.monotonic()
    selector.eval().requires_grad_(False)
    root = Path(rt['run_root']) / dataset
    proof = dict(status='SOURCE_FROZEN', dataset=dataset, code_commit=rt['code_commit'], seed=SEED, steps=STEPS,
                 backbone_run_id=BACKBONE, backbone_commit=BACKBONE_COMMIT, backbone_frozen=True,
                 fit_source_u=FIT, screen_source_u=SCREEN, source_tx_reads=0, source_v_reads=0, target_reads=0,
                 ranker_parameters=sum(p.numel() for p in selector.ranker.parameters()),
                 total_parameters=sum(p.numel() for p in selector.parameters()), threshold=ADVANTAGE,
                 setup_seconds=setup_done - started, training_seconds=fit_done - setup_done)
    with (root / 'model.pt').open('xb') as stream:
        torch.save(dict(model=selector.state_dict(), proof=proof), stream)
    training.write_atomic(root / 'fit.json', proof)

    packets = prior.packet_arrays(source, screen, dataset)
    clean = prior.unit_iq(packets)
    views = {}
    for view in SCENES:
        observation = clean if view == 'clean' else as_complex(probe.practical_observations(packets, screen, dataset, view))
        views[view] = evaluate(selector, profile(selector, teacher, clean, observation, batch))
    result = dict(status='SOURCE_SCREENED', dataset=dataset, packets=SCREEN, code_commit=rt['code_commit'],
                  source_tx_reads=0, source_v_reads=0, target_reads=0, passes=accepts(views), views=views)
    training.write_atomic(root / 'screen.json', result)
    print('UNIFIED_SELECTOR_SOURCE_SCREENED', dataset, result['passes'], flush=True)


def dispatch(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the registered source-only selector root')
    if not set(GPUS.values()) <= training.eligible_gpus():
        raise ValueError('A registered GPU does not have the required free memory')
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
    exits = {dataset: job.wait() for dataset, job in jobs.items()}
    if any(exits.values()):
        training.write_atomic(state, dict(status='FAILED', exit_codes=exits))
        raise RuntimeError('At least one selector worker failed')
    results = [read(root / dataset / 'screen.json') for dataset in GPUS]
    if any(row['status'] != 'SOURCE_SCREENED' for row in results):
        raise ValueError('Incomplete selector source screen')
    training.write_atomic(state, dict(status='COMPLETE', source_screen_pass=all(row['passes'] for row in results)))


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit

    source = read(context)
    rt = {key: source[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(repo),
              release_root=str(project / 'releases' / (RUN + '-release')), run_root=str(project / 'runs' / RUN),
              external_releases=[str(project / 'runs' / BACKBONE / domain / 'model.pt') for domain in GPUS])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker'):
        command = commands.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('dataset', choices=tuple(GPUS))
    command = commands.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        command.add_argument('--' + field, required=True, type=Path)
    args = vars(parser.parse_args())
    action = args.pop('action')
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**args)
