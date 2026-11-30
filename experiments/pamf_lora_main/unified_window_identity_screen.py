"""Train one short-time restorer to protect and repair separate source cases."""

import argparse
from functools import partial
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read, tensor
from experiments.pamf_lora_main import unified_input_restorer_screen as prior
from experiments.pamf_lora_main import unified_phase_feedback_source_probe as probe
from experiments.pamf_lora_main import unified_phase_feedback_train as training
from experiments.pamf_lora_main import unified_window_projection_probe as projection
from experiments.pamf_lora_main import unified_window_restorer_screen as window_screen
from experiments.pamf_lora_main.dura_real_gain_fit import as_complex
from experiments.pamf_lora_main.shared_practical_pairs_run import teacher_kl
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main.unified_window_restorer import UnifiedWindowRestorer


MODULE = 'experiments.pamf_lora_main.unified_window_identity_screen'
RUN = '20261130-phase1-unified-window-identity-source-s2026113217-r01'
SAMPLER_SEED, SCREEN_SEED = 2026113217, 2026113218
GPUS = {'lora': 3, 'wisig': 5}
BASE = {
    'lora': ('20261130-phase1-unified-window-restorer-source-s2026113191-r02',
             'd283a4ef6286a2acb680fb0ad571b93cf9eb9c84'),
    'wisig': ('20261130-phase1-unified-window-restorer-source-s2026113191-r01',
              'a261021d6ceed92b63682695e5cbc46b3f293e23'),
}
MARGIN = .5


def partition(ids):
    fit, earlier = window_screen.partition(ids)
    excluded = np.concatenate((window_screen.earlier_panels(ids), fit, earlier, projection.partition(ids)))
    free = ids[~np.isin(ids, excluded)]
    subset = np.random.default_rng(SCREEN_SEED).choice(free, projection.COUNT, replace=False)
    return fit, subset


def load_baseline(project, dataset):
    run, commit = BASE[dataset]
    folder = project / 'runs' / run / dataset
    proof = read(folder / 'fit.json')
    required = dict(status='SOURCE_FROZEN', dataset=dataset, architecture='UnifiedWindowRestorer',
                    code_commit=commit, seed=window_screen.SEED, steps=window_screen.STEPS,
                    fit_source_u=window_screen.FIT_COUNT, batch=window_screen.BATCH[dataset],
                    soft_clean_teacher=True, F_trained=False, source_tx_reads=0, source_v_reads=0, target_reads=0)
    if any(proof.get(key) != value for key, value in required.items()):
        raise ValueError('Expected the frozen, source-only uniform-loss baseline')
    payload = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True)
    if payload['proof'] != proof:
        raise ValueError('Frozen reference weights and source record disagree')
    model = UnifiedWindowRestorer().eval().requires_grad_(False)
    model.load_state_dict(payload['model'], strict=True)
    return model


@torch.no_grad()
def source_references(teacher, clean, received, batch):
    ref_logits, raw_logits = [], []
    for ref, raw in zip(clean.split(batch), received.split(batch), strict=True):
        expected, observed = teacher(torch.cat((ref, raw))).chunk(2)
        ref_logits.append(expected)
        raw_logits.append(observed)
    clean_logits, received_logits = torch.cat(ref_logits), torch.cat(raw_logits)
    if not bool(clean_logits.isfinite().all() & received_logits.isfinite().all()):
        raise FloatingPointError('Nonfinite frozen source reference')
    return clean_logits, received_logits


def repair_or_protect(clean_logits, raw_logits):
    confidence, label = clean_logits.softmax(1).max(1)
    repair = (confidence >= probe.CONFIDENCE) & (label != raw_logits.argmax(1))
    return (np.asarray(repair.nonzero().flatten().tolist(), dtype=np.int64),
            np.asarray((~repair).nonzero().flatten().tolist(), dtype=np.int64))


def identity_loss(model, teacher, clean, received, ref_logits, raw_logits):
    # Every step places the balanced repair arm first and the protect arm second.
    fused, preserved = model(torch.cat((received, clean))).chunk(2)
    updated, clean_updated = teacher(torch.cat((fused, preserved))).chunk(2)
    repair, protect = updated.chunk(2)
    ref_repair, _ = ref_logits.chunk(2)
    _, raw_protect = raw_logits.chunk(2)
    _, corrected_protect = fused.chunk(2)
    _, received_protect = received.chunk(2)
    identity = ref_repair.argmax(1)
    intended = repair.gather(1, identity[:, None]).squeeze(1)
    alternative = repair.masked_fill(F.one_hot(identity, repair.shape[1]).bool(), -torch.inf).amax(1)
    margin_loss = (MARGIN - (intended - alternative)).relu().mean()
    clean_power = clean.abs().square().mean(-1).clamp_min(1.e-8)
    raw_power = received_protect.abs().square().mean(-1).clamp_min(1.e-8)
    return (teacher_kl(ref_repair, repair) + .5 * margin_loss
            + teacher_kl(raw_protect, protect)
            + .25 * training.squared_error(corrected_protect, received_protect, raw_power)
            + .5 * teacher_kl(ref_logits, clean_updated)
            + 1.5 * training.squared_error(preserved, clean, clean_power))


def fused_only(model, values, *, return_branches=False):
    wave = model(values)
    return (wave,) if return_branches else wave


def passes(views):
    def net(scene):
        row = views[scene]['identity/fused']['all']
        return row['recovered'] - row['lost']
    return net('practical_low_urban') >= 6 and net('practical_high') >= 0 and net('clean') >= -2


def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the preregistered balanced source training row')
    started = time.monotonic()
    project = Path(rt['project'])
    baseline = load_baseline(project, dataset)
    source, ids, spawn_imports = window_screen.source_with_spawn_path(rt, dataset)
    fit_ids, score_ids = partition(np.asarray(ids))
    packets = prior.packet_arrays(source, fit_ids, dataset)
    simulated = window_screen.fit_observations(packets, fit_ids, dataset, spawn_imports=spawn_imports)
    teacher = source_teacher(rt, dataset)
    clean, observed = prior.unit_iq(packets), as_complex(simulated)
    batch = window_screen.BATCH[dataset]
    clean_logits, raw_logits = source_references(teacher, clean, observed, batch)
    repair, protect = repair_or_protect(clean_logits, raw_logits)
    half = batch // 2
    if min(len(repair), len(protect)) < half:
        raise ValueError('Both fit strata need enough independent source packets for one balanced batch')
    torch.manual_seed(window_screen.SEED)
    model = UnifiedWindowRestorer().to(clean.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.e-4, weight_decay=1.e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, window_screen.STEPS, eta_min=3.e-5)
    rng = np.random.default_rng(SAMPLER_SEED)
    fit_started = time.monotonic()
    for step in range(1, window_screen.STEPS + 1):
        selected = np.concatenate((rng.choice(repair, half, replace=False), rng.choice(protect, half, replace=False)))
        indices = tensor(selected, clean.device)
        optimizer.zero_grad(set_to_none=True)
        loss = identity_loss(model, teacher, clean[indices], observed[indices], clean_logits[indices], raw_logits[indices])
        if not bool(loss.isfinite()):
            raise FloatingPointError('Nonfinite balanced source loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if step == 1:
            for head in (model.gain, model.phase):
                gradient = head.weight.grad
                if gradient is None or not bool(gradient.abs().amax() > 0):
                    raise FloatingPointError('Both restoration branches must have a real source gradient')
            print('UNIFIED_IDENTITY_REAL_SOURCE_SMOKE', dataset, 'PASS', flush=True)
        optimizer.step()
        schedule.step()
        if step == 1 or step % 100 == 0:
            print('UNIFIED_IDENTITY_SOURCE_STEP', dataset, step, float(loss.detach()), flush=True)
    torch.cuda.synchronize()
    model.eval().requires_grad_(False)
    proof = dict(status='SOURCE_FROZEN', dataset=dataset, architecture=type(model).__name__,
                 code_commit=rt['code_commit'], seed=window_screen.SEED, steps=window_screen.STEPS, batch=batch,
                 sampler_seed=SAMPLER_SEED, fit_source_u=window_screen.FIT_COUNT,
                 repair_source=len(repair), protect_source=len(protect), reference_confidence=probe.CONFIDENCE,
                 repair_margin=MARGIN, F_trained=False, source_tx_reads=0, source_v_reads=0, target_reads=0,
                 parameters=sum(p.numel() for p in model.parameters()),
                 setup_seconds=fit_started-started, training_seconds=time.monotonic()-fit_started)
    root = Path(rt['run_root']) / dataset
    with (root / 'model.pt').open('xb') as file:
        torch.save(dict(proof=proof, model=model.state_dict()), file)
    training.write_atomic(root / 'fit.json', proof)
    screen_started = time.monotonic()
    packets = prior.packet_arrays(source, score_ids, dataset)
    reference = prior.unit_iq(packets)
    practical = projection.screening_views(packets, score_ids, dataset, spawn_imports)
    models = {'identity': partial(fused_only, model),
              'uniform': partial(fused_only, baseline.to(reference.device))}
    with torch.no_grad():
        views = {view: probe.measure(models, teacher, reference, values, batch, branches=('fused',))
                 for view, values in {'clean': reference, **practical}.items()}
    result = dict(status='SOURCE_SCREENED', dataset=dataset, packets=projection.COUNT, source_role='U_s',
                  training_commit=rt['code_commit'], source_tx_reads=0, source_v_reads=0, target_reads=0,
                  baseline_run=BASE[dataset][0], baseline_commit=BASE[dataset][1],
                  passes=passes(views), screen_seconds=time.monotonic()-screen_started, views=views)
    training.write_atomic(root / 'screen.json', result)
    print('UNIFIED_IDENTITY_SOURCE_SCREENED', dataset, result['passes'], flush=True)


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
