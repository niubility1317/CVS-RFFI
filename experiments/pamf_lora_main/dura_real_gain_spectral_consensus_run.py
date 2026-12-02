"""Fit and test a three-proposal real-magnitude fusion on WiSig Practical."""

import argparse
from copy import deepcopy
from functools import partial
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_late_shared_prior_run as panels
from experiments.pamf_lora_main import dura_real_gain_receiver_agreement_run as previous
from experiments.pamf_lora_main.dura_real_gain_spectral_consensus import (
    SpectralConsensus, protect, spectrum,
)


DATASET = 'wisig'
RUN = '20261203-phase1-wisig-spectral-consensus-s2026120399-r01'
RUNS = {DATASET: RUN}
SEED = 2026120399
STEPS, BATCH, HOLDOUT = 360, 30, 32
LEARNING_RATE = .001
VIEWS = ('clean', 'practical_low_suburban')
HISTORY = (*previous.HISTORY, previous.RUNS[DATASET])
POLICY = dict(previous.POLICY, seeds={'wisig': SEED})
REPLICA = '20261203-phase1-unified-relative-map-replication-s2026120371-r01/wisig'
FRONT = '20261202-phase1-wisig-supervised-front-s2026121449-r01'
SOFT = '20261202-phase1-wisig-recent-fusion-formal-s2026121409-r01'
RETENTION = '20261130-phase1-wisig-source-r17-mv-s2026114961-r01'
ARMS = ('original_front', 'soft_identity', 'branch_retention')
PREFIXES = {'soft_identity': 'soft_', 'branch_retention': 'retention_', 'uniform': 'uniform_'}
BASE = previous.earlier.base


def contract():
    return dict(status='SOURCE_FROZEN', run_id=RUN, dataset=DATASET, seed=SEED, steps=STEPS,
                batch=BATCH, holdout_per_session=HOLDOUT, loss='paired_practical_soft_KL_and_front_regret',
                source_U=6480, source_per_session=432, source_sessions=15, F_teacher='Tri_default_head',
                proposals=list(ARMS), proposal_sources=[FRONT, SOFT + '/soft_identity', RETENTION],
                trainable='spectral_simplex_weights', source_tx_reads=0, source_v_reads=0, target_reads=0)


def bind(rt):
    original, source, ids, parent, reader = BASE.bind_source(rt)
    from experiments.pamf_lora_main import dura_real_gain_multiview_formal as staged
    from experiments.pamf_lora_main import dura_real_gain_original_front_formal as front
    from experiments.pamf_lora_main import dura_real_gain_recent_formal as recent
    from experiments.pamf_lora_main.dura_real_gain_scratch import WiSigScratchFusion

    if (front.SOURCE_RUN, recent.RUNS[DATASET], staged.TRAIN[DATASET]) != (FRONT, SOFT, RETENTION):
        raise ValueError('Expected the three registered lawful source fits')
    first, _ = front.load_source_fit(rt, deepcopy(parent))
    soft_rt = dict(rt, run_root=str(Path(rt['project']) / 'runs' / SOFT))
    second = next(recent.load_fits(soft_rt, parent))
    third = WiSigScratchFusion().to(BASE.DEVICE).eval().requires_grad_(False)
    third.load_state_dict(staged.load_staged_checkpoint(Path(rt['project']), DATASET), strict=True)
    return original, source, ids, (first, second, third), reader


@torch.no_grad()
def inputs(models, raw):
    first, second, third = models
    options = torch.stack((first.recover(raw)[0], second.recover(raw)[0], third(raw)), dim=1)
    local, scale, observed, coarse, action, variance = first.observation(raw)
    trust = first.observation_trust(observed, coarse, local / scale, action, variance).reshape(len(raw), 1)
    power = observed.abs().square().mean(-1).clamp_min(1e-8)
    errors = torch.stack([(observed - action(x / scale)).abs().square().mean(-1) / power
                          for x in options.unbind(1)], dim=1)
    feature, branches = spectrum(raw, options, errors, trust)
    return feature, branches, trust, options


def recover(head, feature, branches, trust, clean):
    from experiments.pamf_lora_main.dura_real_gain_echo_identity import CLEAN_TRUST_LIMIT

    return protect(head(feature, branches), clean, trust, CLEAN_TRUST_LIMIT)


@torch.no_grad()
def cache_inputs(models, reader, views):
    features, spectra, strengths, clean_end, references = [], [], [], [], []
    for raw in views.split(128):
        feature, branches, trust, options = inputs(models, raw)
        features.append(feature)
        spectra.append(branches)
        strengths.append(trust)
        clean_end.append(options[:, -1])
        references.append(reader(options[:, 0]))
    return tuple(torch.cat(x).unflatten(0, (3, -1))
                 for x in (features, spectra, strengths, clean_end, references))


def smoke(rt, original, source, ids, models, reader):
    raw = original.joint.as_complex(original.joint.source_io.packet_arrays(source, ids[:2], DATASET))
    feature, branches, trust, options = inputs(models, raw)
    head = SpectralConsensus().to(BASE.DEVICE)
    restored = recover(head, feature, branches, trust, options[:, -1])
    if restored.shape != (2, 256) or restored.dtype != torch.complex64:
        raise ValueError('The candidate must retain native WiSig complex IQ before I/Q packing')
    if reader(restored).shape != (2, 6) or not bool(restored.isfinite().all()):
        raise ValueError('Expected the frozen six-way default head on real source IQ')
    # The learnable phase and nonnegative magnitude mix must propagate a source gradient.
    loss = (head(feature, branches) - options[:, 0]).abs().square().mean()
    gradient = torch.autograd.grad(loss, head.weight[-1].bias)[0]
    if not bool(gradient.isfinite().all() & (gradient.abs().sum() > 0.)):
        raise ValueError('The native spectrum mix must have finite nonzero source gradients')
    print('SPECTRAL_CONSENSUS_REAL_SOURCE_SMOKE_PASS', rt['dataset'], flush=True)
    return raw


def fit(rt, models, ids, reader):
    from experiments.pamf_lora_main.dura_real_gain_unified_fingerprint import checked_pair_cache
    from experiments.pamf_lora_main.dura_real_gain_unified_source_coverage import balanced_schedule

    torch.manual_seed(SEED)
    proof = contract()
    cache, (clean, left, right), _, _ = checked_pair_cache(rt, ids, proof)
    n = len(clean)
    targets = cache['clean_logits'].to(BASE.DEVICE)
    clean = clean.to(BASE.DEVICE)
    if targets.shape != (n, 6) or targets.dtype != torch.float32:
        raise ValueError('Expected the known source Clean soft reference')
    with torch.no_grad():
        torch.testing.assert_close(reader(clean[::432]), targets[::432], rtol=1e-5, atol=1e-5)
    rng = np.random.default_rng(SEED)
    order = np.stack([g * 432 + rng.permutation(432) for g in range(15)])
    fit_rows, reserve = order[:, :-HOLDOUT], order[:, -HOLDOUT:]
    schedule = fit_rows.ravel()[balanced_schedule(15, fit_rows.shape[1], STEPS, BATCH, rng)]
    start = monotonic()
    torch.cuda.reset_peak_memory_stats()
    feature, branch, trust, clean_end, reference = cache_inputs(
        models, reader, torch.cat((left.to(BASE.DEVICE), right.to(BASE.DEVICE), clean)))
    torch.cuda.synchronize()
    prep_seconds = monotonic() - start
    head = SpectralConsensus().to(BASE.DEVICE)
    train = torch.tensor(fit_rows.ravel().tolist(), dtype=torch.long, device=BASE.DEVICE)
    head.calibrate(feature[:, train])
    optim = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=.01)
    target_log = targets.log_softmax(-1)
    target_probability = target_log.exp()

    def losses(rows):
        restored = recover(head, feature[:, rows], branch[:, rows], trust[:, rows], clean_end[:, rows])
        actual = reader(restored.flatten(0, 1)).reshape(3, len(rows), 6).log_softmax(-1)
        reference_log = reference[:, rows].log_softmax(-1)
        kl = (target_probability[rows] * (target_log[rows] - actual)).sum(-1)
        original_kl = (target_probability[rows] * (target_log[rows] - reference_log)).sum(-1)
        regret = (kl[:2] - original_kl[:2]).relu()
        error = (restored - clean[rows]).abs().square().mean(-1)
        error = error / clean[rows].abs().square().mean(-1).clamp_min(1e-8)
        return kl, regret, error

    start = monotonic()
    for step, indices in enumerate(schedule, 1):
        rows = torch.tensor(indices.tolist(), dtype=torch.long, device=BASE.DEVICE)
        kl, regret, error = losses(rows)
        loss = (.5 * kl[:2].mean() + .5 * kl[:2].amax(0).mean() + 2.5 * kl[-1].mean()
                + regret.mean() + .08 * error.mean())
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optim.step()
        if step == 1 or step % 60 == 0:
            print('SPECTRAL_CONSENSUS_FIT', step, float(loss.detach()), flush=True)
    torch.cuda.synchronize()
    train_seconds = monotonic() - start
    with torch.no_grad():
        held = torch.tensor(reserve.ravel().tolist(), dtype=torch.long, device=BASE.DEVICE)
        holdout = losses(held)[0].mean(-1).tolist()
    proof.update(learning_rate=LEARNING_RATE, training_rows=fit_rows.size, holdout_rows=reserve.size,
                 holdout_kl=holdout, preparation_seconds=prep_seconds, fit_seconds=train_seconds,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                 trained_parameters=sum(p.numel() for p in head.parameters()),
                 parameters=sum(p.numel() for model in (*models, head) for p in model.parameters()))
    root = Path(rt['run_root'])
    with (root / 'model.pt').open('xb') as file:
        torch.save(dict(proof=proof, state=head.state_dict()), file)
    write(root / 'fit.json', proof)


@torch.no_grad()
def predict(rt, original, source, ids, models, reader):
    from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
    from experiments.pamf_lora_main.dura_real_gain_spectral_prior_run import latency

    root = Path(rt['run_root'])
    proof = read(root / 'fit.json')
    checkpoint = torch.load(root / 'model.pt', map_location=BASE.DEVICE, weights_only=True)
    if checkpoint['proof'] != proof or any(proof.get(k) != v for k, v in contract().items()):
        raise ValueError('Expected the fixed lawful source weights for this run')
    head, uniform = (SpectralConsensus().to(BASE.DEVICE).eval() for _ in range(2))
    head.load_state_dict(checkpoint['state'], strict=True)

    def restored(raw):
        feature, branches, trust, options = inputs(models, raw)
        return recover(head, feature, branches, trust, options[:, -1])

    def classify(raw):
        wave = original.joint.as_complex(raw)
        feature, branches, trust, options = inputs(models, wave)
        result = recover(head, feature, branches, trust, options[:, -1])
        mean = recover(uniform, feature, branches, trust, options[:, -1])
        contrast = (result - options[:, 0]).norm(dim=-1) / options[:, 0].norm(dim=-1).clamp_min(1e-8)
        prediction = reader(torch.cat((result, *options.unbind(1), mean)))
        if prediction.shape != (5 * len(wave), 6) or not bool(prediction.isfinite().all()):
            raise ValueError('Expected five complete native recovery decisions')
        choice, anchor, soft, retention, uniform_mix = prediction.argmax(-1).to(torch.int16).reshape(5, -1)
        return tuple(np.from_dlpack(x.cpu()) for x in
                     (choice, anchor, contrast.tanh(), soft, retention, uniform_mix))

    sample = original.joint.source_io.packet_arrays(source, ids[:2], DATASET)
    if classify(sample)[0].shape != (2,):
        raise ValueError('Real source prediction failed before query access')
    latency(root, DATASET, sample[:1], lambda raw: (None, restored(raw)), reader)
    print('SPECTRAL_CONSENSUS_FROZEN_READOUT_PASS', DATASET, flush=True)
    panel = read(root / 'panel.json')
    output = {}
    for view, observations in screen.wisig_observations(rt, panel, views=VIEWS):
        screen.store_view(output, view, (observations[i:i+128] for i in range(0, len(observations), 128)),
                          classify, auxiliary=tuple(PREFIXES.values()))
    screen.write_predictions(root, DATASET, panel['receiver'], panel['count'], output, views=VIEWS)


def score(args):
    from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as scoring
    from experiments.pamf_lora_main.dura_real_gain_formal_score import load_vector, validate_frozen
    from experiments.pamf_lora_main.dura_real_gain_windowed_prior_run import group_scores

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('Expected independent CPU scoring and a fresh output')
    if read(args.screen / 'state.json')['status'] != 'PREDICTIONS_FROZEN':
        raise ValueError('Incomplete frozen screen')
    panel, arrays = screen.frozen(args.screen, DATASET, **POLICY, views=VIEWS)
    n = panel['count']
    comparisons = {'original_front': 'anchor_', **PREFIXES}
    extras = {name: {v: arrays[prefix + v] for v in VIEWS} for name, prefix in comparisons.items()}
    if any(x.dtype != np.int16 or x.shape != (n,) or ((x < 0) | (x >= 6)).any()
           for values in extras.values() for x in values.values()):
        raise ValueError('Incomplete proposal comparisons')
    replica = args.project / 'runs' / REPLICA
    validate_frozen(replica, 168000, 'fusion')
    take = np.asarray(panel['reference_indices'])
    ids = np.load(replica / 'physical_ids.npy', allow_pickle=False)
    if ids[take].tolist() != panel['physical_ids']:
        raise ValueError('The new-seed formal predictions must match the registered WiSig packet order')
    extras['relative_map_replica'] = {v: load_vector(replica / f'{v}.prediction.npy', len(ids), 6)[take]
                                     for v in VIEWS}

    def summarize(kind, predictions, labels, *, receiver, seed):
        result = scoring.finish(kind, predictions, labels, receiver=receiver, seed=seed, views=VIEWS)
        result['clean_pairs'] = {name: scoring.paired(predictions['candidate']['clean'], row['clean'], labels, seed)
                                 for name, row in predictions.items() if name != 'candidate'}
        result['by_tx'] = group_scores(predictions, labels, labels, VIEWS)
        truth = read(args.project/'runs'/'20260927-phase1-baselines-final-clean-satellite-m5-r01/data/truth.json')
        rows = [truth[x] for x in panel['physical_ids']]
        if {str(x['receiver']) for x in rows} != {'14-7'}:
            raise ValueError('The fixed panel must belong to WiSig 14-7')
        result['by_day'] = group_scores(predictions, labels, np.asarray([str(x['day']) for x in rows]), VIEWS)
        result['median_relative_edit'] = {v: float(np.arctanh(np.median(arrays['dose_' + v]))) for v in VIEWS}
        return result

    result = scoring.score_wisig(args, panel, {v: arrays[v] for v in VIEWS}, additional=extras,
                                 views=VIEWS, summarize=summarize)
    write(args.output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='stage', required=True)
    for stage in ('dispatch', 'smoke', 'fit', 'predict'):
        commands.add_parser(stage).add_argument('runtime', type=Path)
    release = commands.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        release.add_argument('--' + name, type=Path, required=True)
    truth = commands.add_parser('score')
    for name in ('screen', 'project', 'output'):
        truth.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if args.stage == 'score':
        score(args)
        return
    if args.stage == 'publish':
        from experiments.pamf_lora_main.dura_real_gain_unified_source_coverage_run import RUNS as source_cache

        paths = (FRONT, SOFT + '/soft_identity', RETENTION)
        sources = tuple(f'{folder}/{name}' for folder in paths for name in ('fit.json', 'model.pt'))
        sources += (f'{FRONT}/state.json', f'{source_cache[DATASET]}/fit.json',
                    f'{source_cache[DATASET]}/legal-source-pairs.pt')
        BASE.publish(args.repo, args.output, args.context, args.ssh_config, DATASET, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=HISTORY, additional_sources=sources)
        return
    rt = read(args.runtime)
    if (rt['run_id'], rt['dataset']) != (RUN, DATASET):
        raise ValueError('Unexpected spectral-consensus run identity')
    if args.stage == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        select = partial(panels.panel, excluded_panels=HISTORY, excluded_count=6000,
                         count=POLICY['counts'][DATASET], seed=SEED)
        run_stages(args.runtime, rt, __spec__.name, select, gpu_index=(0, 7), minimum_free_mib=8192)
        return
    numerical_policy()
    original, source, ids, models, reader = bind(rt)
    if args.stage == 'smoke':
        smoke(rt, original, source, ids, models, reader)
    elif args.stage == 'fit':
        fit(rt, models, ids, reader)
    else:
        predict(rt, original, source, ids, models, reader)


if __name__ == '__main__':
    main()
