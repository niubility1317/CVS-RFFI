"""Fit aligned spectral responses and a disjoint-source packet utility policy."""

import argparse
from functools import partial
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read, tensor
from experiments.pamf_lora_main import unified_input_restorer_screen as source_io
from experiments.pamf_lora_main import unified_packet_selector_screen as picker
from experiments.pamf_lora_main import unified_phase_feedback_train as training
from experiments.pamf_lora_main import unified_receive_sync_probe as sync_probe
from experiments.pamf_lora_main import unified_sync_component_probe as checkpoint
from experiments.pamf_lora_main import unified_sync_gain_screen as sync_trial
from experiments.pamf_lora_main import unified_window_alignment_probe as alignment
from experiments.pamf_lora_main import unified_window_identity_screen as identity
from experiments.pamf_lora_main import unified_window_projection_probe as projection
from experiments.pamf_lora_main import unified_window_restorer_screen as window_screen
from experiments.pamf_lora_main.dura_real_gain_fit import as_complex
from experiments.pamf_lora_main.shared_practical_pairs_run import teacher_kl
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main.unified_packet_selector import choose_route
from experiments.pamf_lora_main.unified_routed_recovery_model import ADVANTAGE, BAND, ROUTES, UnifiedRoutedRestorer
from experiments.pamf_lora_main.unified_sync_gain_model import MAX_SHIFT
from experiments.pamf_lora_main.unified_window_restorer import window_spectrum


MODULE = 'experiments.pamf_lora_main.unified_routed_recovery_screen'
RUN = '20261130-phase1-unified-routed-spectral-sync-source-s2026113267-r01'
SEED = 2026113267
GPUS = {'lora': 3, 'wisig': 5}
POLICY_COUNT = 1024
STEPS_MASK, STEPS_GUIDE, STEPS_POLICY = 400, 200, 500
POLICY_BATCH = 128


def partition(ids):
    fit, window_panel = window_screen.partition(ids)
    _, identity_panel = identity.partition(ids)
    _, sync_panel = sync_trial.partition(ids)
    used = np.concatenate((window_screen.earlier_panels(ids), fit, window_panel, identity_panel,
                           projection.partition(ids), sync_probe.partition(ids), sync_panel))
    free = ids[~np.isin(ids, used)]
    new = np.random.default_rng(SEED + 1).choice(free, POLICY_COUNT + projection.COUNT, replace=False)
    return fit, new[:POLICY_COUNT], new[POLICY_COUNT:]


@torch.no_grad()
def mask_targets(spectral, clean, received, batch):
    targets, weights = [], []
    for ref, raw in zip(clean.split(batch), received.split(batch), strict=True):
        replays, _, _ = alignment.aligned_replays(ref, raw, max_shift=MAX_SHIFT)
        native, scale = spectral.analyse(raw)
        expected = window_spectrum(replays[2] / scale, spectral.window)
        _, _, response = projection.bounded_response(expected, native, BAND)
        power = native.abs().square().unflatten(-1, (-1, BAND)).sum(-1).sqrt()
        support = power / power.mean((-1, -2), keepdim=True).clamp_min(1.e-6)
        targets.append(response)
        weights.append(support.clamp_max(6.))
    return torch.cat(targets), torch.cat(weights)


def response_loss(spectral, clean, raw, expected, weights):
    spectrum, scale = spectral.analyse(torch.cat((raw, clean)))
    restored_response, clean_response = spectral.responses(spectrum).chunk(2)
    loss = ((restored_response - expected).abs().square() * weights).mean()
    loss = loss + .75 * (clean_response - 1).abs().square().mean()
    return loss, spectrum[:len(raw)], scale[:len(raw)], restored_response


@torch.no_grad()
def profile(model, teacher, clean, observation, batch):
    features, ref_labels, labels, confidence = [], [], [], []
    for ref, raw in zip(clean.split(batch), observation.split(batch), strict=True):
        options, state = model.options(raw)
        ref_logits, predictions = picker.route_logits(teacher, ref, options)
        if not all(bool(x.isfinite().all()) for x in (state, ref_logits, predictions)):
            raise FloatingPointError('Nonfinite paired profile')
        label = ref_logits.argmax(1)
        indices = label[:, None, None].expand(-1, len(ROUTES), 1)
        features.append(state)
        ref_labels.append(label)
        labels.append(predictions.argmax(-1))
        confidence.append(predictions.softmax(-1).gather(2, indices).squeeze(2))
    return tuple(torch.cat(items) for items in (features, ref_labels, labels, confidence))


@torch.no_grad()
def readouts(model, profile_data):
    features, reference, predictions, _ = profile_data
    correct = predictions == reference[:, None]
    raw = correct[:, 0]
    route = choose_route(model.ranker(features), ADVANTAGE)
    selected = correct.gather(1, route[:, None]).squeeze(1)
    return dict(raw=picker.counts(raw, raw), selected=picker.counts(raw, selected),
                oracle=picker.counts(raw, correct.any(1)),
                candidates={key: picker.counts(raw, values)
                            for key, values in zip(ROUTES, correct.unbind(1), strict=True)},
                route_counts={key: int((route == n).sum()) for n, key in enumerate(ROUTES)})


def passes(views):
    def net(name):
        selected = views[name]['selected']
        return selected['recovered'] - selected['lost']
    return net('practical_low_urban') >= 6 and net('practical_high') >= 0 and net('clean') >= -2


def train_steps(module, loss_at, device, *, size, batch, steps, seed, lr, label, dataset, clip_modules=None,
                sample_indices=None):
    optimizer = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=1.e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.1 * lr)
    rng = np.random.default_rng(seed)
    clip_modules = (module,) if clip_modules is None else clip_modules
    for step in range(1, steps + 1):
        rows = rng.choice(size, batch, replace=False) if sample_indices is None else sample_indices(rng, batch)
        i = tensor(rows, device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_at(i)
        if not bool(loss.isfinite()):
            raise FloatingPointError('Nonfinite routed recovery objective')
        loss.backward()
        for group in clip_modules:
            torch.nn.utils.clip_grad_norm_(group.parameters(), 1., error_if_nonfinite=True)
        if step == 1:
            if any(p.grad is None for p in module.parameters()):
                raise ValueError('A trainable routed stage has no real-source gradient')
            print('UNIFIED_ROUTED_REAL_SOURCE_SMOKE', dataset, label, 'PASS', flush=True)
        optimizer.step()
        schedule.step()
        if step == 1 or step % 100 == 0:
            print('UNIFIED_ROUTED_SOURCE_STEP', dataset, label, step, float(loss.detach()), flush=True)


def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the registered routed recovery worker')
    started = time.monotonic()
    source, ids, spawn_paths = window_screen.source_with_spawn_path(rt, dataset)
    fit, policy, score = partition(np.asarray(ids))
    selected = np.concatenate((fit, policy))
    packets = source_io.packet_arrays(source, selected, dataset)
    practical = window_screen.fit_observations(packets, selected, dataset, spawn_imports=spawn_paths)
    all_clean, all_raw = source_io.unit_iq(packets), as_complex(practical)
    clean, policy_clean = all_clean.split((len(fit), len(policy)))
    raw, policy_raw = all_raw.split((len(fit), len(policy)))
    batch, mask_batch = window_screen.BATCH[dataset], sync_trial.SYNC_BATCH[dataset]
    device = clean.device
    frozen = checkpoint.load_model(Path(rt['project']), dataset, device)
    torch.manual_seed(SEED)
    model = UnifiedRoutedRestorer().to(device)
    model.sync.load_state_dict(frozen.sync.state_dict(), strict=True)
    del frozen
    model.sync.eval().requires_grad_(False)
    targets, weights = mask_targets(model.spectral, clean, raw, mask_batch)
    timed = {}
    mask_started = time.monotonic()
    timed['source_setup_seconds'] = mask_started - started

    def mask_loss(indices):
        return response_loss(model.spectral, clean[indices], raw[indices], targets[indices], weights[indices])[0]

    train_steps(model.spectral, mask_loss, device, size=len(fit), batch=mask_batch, steps=STEPS_MASK,
                seed=SEED, lr=.001, label='mask', dataset=dataset)
    torch.cuda.synchronize()
    mask_done = time.monotonic()
    timed['mask_seconds'] = mask_done - mask_started
    teacher = source_teacher(rt, dataset)
    clean_logits, raw_logits = identity.source_references(teacher, clean, raw, batch)
    guide_logits = torch.where((clean_logits.argmax(1) == raw_logits.argmax(1))[:, None], raw_logits, clean_logits)
    guide_started = time.monotonic()
    timed['guide_setup_seconds'] = guide_started - mask_done

    def guide_loss(indices):
        values = raw[indices]
        mask, spectra, scale, response = response_loss(model.spectral, clean[indices], values,
                                                        targets[indices], weights[indices])
        output = model.spectral.synthesize(values, spectra, scale, response)
        return mask + .35 * teacher_kl(guide_logits[indices], teacher(output))

    train_steps(model.spectral, guide_loss, device, size=len(fit), batch=batch, steps=STEPS_GUIDE,
                seed=SEED + 2, lr=.0003, label='guide', dataset=dataset)
    torch.cuda.synchronize()
    guide_done = time.monotonic()
    timed['guide_seconds'] = guide_done - guide_started
    model.spectral.eval().requires_grad_(False)
    disturbed_profile = profile(model, teacher, policy_clean, policy_raw, batch)
    clean_profile = profile(model, teacher, policy_clean, policy_clean, batch)
    features, labels, predictions, margins = (
        torch.cat((left, right)) for left, right in zip(disturbed_profile, clean_profile, strict=True))
    utility = picker.soft_utility(labels, predictions, margins)
    policy_started = time.monotonic()
    timed['policy_setup_seconds'] = policy_started - guide_done

    def policy_loss(indices):
        return F.mse_loss(model.ranker(features[indices]), utility[indices])

    train_steps(model.ranker, policy_loss, device, size=len(features), batch=POLICY_BATCH, steps=STEPS_POLICY,
                seed=SEED + 3, lr=.001, label='policy', dataset=dataset)
    torch.cuda.synchronize()
    timed['policy_seconds'] = time.monotonic() - policy_started
    model.eval().requires_grad_(False)
    proof = dict(status='SOURCE_FROZEN', dataset=dataset, code_commit=rt['code_commit'],
                 architecture=type(model).__name__, parameters=sum(p.numel() for p in model.parameters()),
                 seed=SEED, fit_source_u=len(fit), policy_source_u=len(policy), policy_rows=len(features),
                 steps_mask=STEPS_MASK, steps_guide=STEPS_GUIDE, steps_policy=STEPS_POLICY, advantage=ADVANTAGE,
                 frozen_sync_run=sync_trial.RUN, frozen_sync_commit=checkpoint.PARENT_COMMIT,
                 source_tx_reads=0, source_v_reads=0, target_reads=0, recognizer_trained=False, **timed)
    root = Path(rt['run_root']) / dataset
    with (root / 'model.pt').open('xb') as file:
        torch.save(dict(proof=proof, model=model.state_dict()), file)
    training.write_atomic(root / 'fit.json', proof)
    tested = time.monotonic()
    packets = source_io.packet_arrays(source, score, dataset)
    ref = source_io.unit_iq(packets)
    views = {'clean': ref, **projection.screening_views(packets, score, dataset, spawn_paths)}
    with torch.no_grad():
        output, options, routes = model(views['practical_high'][:batch], return_branches=True)
        if not bool(output.isfinite().all()) or not torch.equal(output, options[torch.arange(len(routes), device=device), routes]):
            raise ValueError('Primary IQ-only readout differs from its selected candidate')
        results = {name: readouts(model, profile(model, teacher, ref, values, batch))
                   for name, values in views.items()}
    record = dict(status='SOURCE_SCREENED', dataset=dataset, code_commit=rt['code_commit'], packets=len(score),
                  source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0,
                  passes=passes(results), screening_seconds=time.monotonic()-tested, views=results)
    training.write_atomic(root / 'screen.json', record)
    print('UNIFIED_ROUTED_SOURCE_SCREENED', dataset, record['passes'], flush=True)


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
    handlers = {
        'dispatch': partial(window_screen.dispatch, run=RUN, module=MODULE, gpus=GPUS),
        'worker': worker,
        'publish': partial(window_screen.publish, run=RUN, module=MODULE),
    }
    handlers[action](**args)
