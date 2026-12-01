"""Fit an IQ-only override of the stronger frozen source recovery branch."""

import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import unified_inherited_routing_screen as previous
from experiments.pamf_lora_main.data import VIEWS
from experiments.pamf_lora_main.unified_inherited_fusion import RAW_PRESERVATION_PROBABILITY, route_iq
from experiments.pamf_restoration.models import complex_iq, pair


MODULE = 'experiments.pamf_lora_main.unified_relative_routing'
RUN = '20261201-phase1-unified-relative-routing-source-s2026120211-r01'
SEED, STEPS, LOSS_COST, MIN_GAIN = 2026120211, 600, 2., .02
GPUS, BATCH, joint = previous.GPUS, previous.BATCH, previous.joint
BRANCHES = ('raw', 'local', 'posterior')
READOUTS = (*BRANCHES, 'previous', 'anchor', 'protected_anchor', 'relative')


def select_anchor(hits):
    return 1 + int(hits[:, 1:].sum(0).argmax())


def relative_targets(hits, anchor):
    # Class indices 0, 1 and 2 denote harm, no change and repair.
    return 1 + hits[:, [0, 3-anchor]].long() - hits[:, anchor:anchor+1].long()


class RelativeRouter(nn.Module):
    def __init__(self, anchor):
        super().__init__()
        if anchor not in (1, 2):
            raise ValueError('Expected an anchor among the two fixed recovery branches')
        self.anchor = anchor
        self.head = nn.Sequential(nn.Linear(12, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 6))

    def forward(self, normalized_features):
        return self.head(normalized_features).reshape(-1, 2, 3)

    def routes(self, normalized_features, raw_weight):
        probabilities = self(normalized_features).softmax(-1)
        advantage = probabilities[:, :, 2] - LOSS_COST * probabilities[:, :, 0]
        best_gain, alternative = advantage.max(1)
        selected = torch.where(best_gain >= MIN_GAIN, (3-self.anchor) * alternative, self.anchor)
        protect = raw_weight >= RAW_PRESERVATION_PROBABILITY
        return torch.where(protect, 0, self.anchor), torch.where(protect, 0, selected)


class UnifiedRelativeRestorer(nn.Module):
    """Same native I/Q contract, frozen dual paths and source-relative routing."""

    def __init__(self, base, anchor):
        super().__init__()
        self.base = base
        self.relative = RelativeRouter(anchor)

    def parts(self, raw):
        parts = self.base.branches(raw)
        old = self.base.gate(parts.features)
        normalized = (parts.features - self.base.gate.center) / self.base.gate.spread
        protect, selected = self.relative.routes(normalized, old[:, 0])
        return parts, old, protect, selected

    def forward(self, received):
        paired = received.ndim == 3
        if paired:
            if received.shape[1:] != (2, 256) or received.dtype != torch.float32 or not len(received):
                raise ValueError('Expected native float32 WiSig I/Q [B,2,256]')
            raw = complex_iq(received)
        else:
            if received.ndim != 2 or received.shape[1] != 8192 or received.dtype != torch.complex64 or not len(received):
                raise ValueError('Expected native complex64 LoRa I/Q [B,8192]')
            raw = received
        parts, _, _, selected = self.parts(raw)
        candidates = torch.stack((parts.raw, parts.local, parts.posterior), 1)
        output = candidates[torch.arange(len(raw), device=raw.device), selected]
        return pair(output) if paired else output


def predictions(teacher, *waves):
    logits = teacher(torch.cat(waves))
    if not bool(logits.isfinite().all()):
        raise FloatingPointError('Nonfinite fixed source prediction')
    return logits.argmax(1).reshape(len(waves), -1).t()


@torch.no_grad()
def fit_examples(base, teacher, raw, raw_logits, clean_logits, batch):
    features, recovery = [], []
    for values in raw.split(batch):
        parts = base.branches(values)
        features.append((parts.features - base.gate.center) / base.gate.spread)
        recovery.append(predictions(teacher, parts.local, parts.posterior))
    features = torch.cat(features)
    decisions = torch.cat((raw_logits.argmax(1, keepdim=True), torch.cat(recovery)), 1)
    hits = decisions == clean_logits.argmax(1, keepdim=True)
    if not all(bool(value.isfinite().all()) for value in (features, raw_logits, clean_logits)):
        raise FloatingPointError('Nonfinite lawful source cache features')
    return features, hits


@torch.no_grad()
def freeze_screen(model, teacher, views, side):
    decisions, selections = {}, {}
    for view, iq in views.items():
        found, selected = [], []
        for raw in iq.split(BATCH[side]):
            parts, old, protect, relative = model.parts(raw)
            old_choice = route_iq(*parts[:3], old, 'raw_protection')[1]
            anchor = torch.full_like(relative, model.relative.anchor)
            pick = torch.stack((old_choice, anchor, protect, relative), 1)
            classified = predictions(teacher, *parts[:3])
            found.append(torch.cat((classified, classified.gather(1, pick)), 1))
            selected.append(pick)
        decisions[view], selections[view] = torch.cat(found), torch.cat(selected)
        print('UNIFIED_RELATIVE_SOURCE_VIEW', side, view, len(iq), flush=True)
    clean = decisions['clean'][:, 0]
    views = {}
    for view, values in decisions.items():
        hit = values == clean[:, None]
        pairs = {}
        for name, comparator in zip(READOUTS[:-1], hit[:, :-1].unbind(1), strict=True):
            repair = int((hit[:, -1] & ~comparator).sum())
            harm = int((~hit[:, -1] & comparator).sum())
            pairs[name] = dict(repaired=repair, harmed=harm, net=repair-harm)
        views[view] = dict(count=len(hit), matches=dict(zip(READOUTS, hit.sum(0).tolist(), strict=True)),
                           paired=pairs, routes={name: chosen.bincount(minlength=len(BRANCHES)).tolist()
                                               for name, chosen in zip(READOUTS[3:], selections[view].unbind(1), strict=True)})
    return views


def source_pass(views):
    comparisons = {}
    for control in ('anchor', 'protected_anchor'):
        deltas = {name: view['paired'][control]['net'] for name, view in views.items()}
        comparisons[control] = dict(deltas=deltas, practical_net=sum(deltas[view] for view in VIEWS[1:]))
    passed = all(item['practical_net'] >= 2 and item['deltas']['clean'] >= 0
                 and item['deltas']['practical_low_urban'] >= 0
                 and min(item['deltas'][view] for view in VIEWS[1:]) >= -2
                 for item in comparisons.values())
    return dict(passes=passed, comparisons=comparisons)


def worker(runtime, side):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Expected the registered source-relative worker')
    started = time.monotonic()
    source, ids, spawn_path = joint.window_screen.source_with_spawn_path(rt, side)
    parent = previous.parent
    past = (parent.prior.SEED+1, parent.SEED+1, previous.SEED, previous.SEVEN_SEED)
    fit, held = parent.prior.stages.previous.partition(np.asarray(ids), followup_seed=SEED+1, excluded_screens=past)
    device = torch.device('cuda')
    clean, raw, clean_logits, raw_logits = parent.cache.load_fit(rt, side, fit, device)
    base = previous.load_model(Path(rt['project']), side, device)
    teacher = joint.source_teacher(rt, side)
    batch = BATCH[side]
    with torch.no_grad():
        sample = raw[:batch]
        _, local, posterior, _ = parent.checked_forward(base, sample, side)
        actual = teacher(torch.cat((clean[:batch], sample)))
        torch.testing.assert_close(actual, torch.cat((clean_logits[:batch], raw_logits[:batch])), rtol=1.e-5, atol=1.e-5)
        if not bool(torch.cat((local, posterior)).isfinite().all()):
            raise FloatingPointError('Invalid source branch smoke')
    print('UNIFIED_RELATIVE_SOURCE_CHECKPOINT_SMOKE', side, 'PASS', flush=True)
    features, hits = fit_examples(base, teacher, raw, raw_logits, clean_logits, batch)
    anchor = select_anchor(hits)
    targets = relative_targets(hits, anchor)
    torch.manual_seed(SEED)
    model = UnifiedRelativeRestorer(base, anchor).to(device)
    with torch.no_grad():
        counts = F.one_hot(targets, num_classes=3).sum(0)
        final = model.relative.head[-1]
        final.bias.copy_(counts.reshape(-1).float().clamp_min(1).log())
    torch.cuda.synchronize()
    prepared = time.monotonic()

    def loss(indices):
        logits = model.relative(features[indices])
        return F.cross_entropy(logits.flatten(0, 1), targets[indices].flatten())

    joint.optimizer.train_steps(model.relative, loss, device, size=len(fit), batch=32, steps=STEPS, seed=SEED,
                                lr=.0015, label='relative-repair-risk', dataset=side)
    torch.cuda.synchronize()
    fitted = time.monotonic()
    model.eval().requires_grad_(False)
    with torch.no_grad():
        native = pair(sample) if side == 'wisig' else sample
        output = model(native)
        if output.shape != native.shape or output.dtype != native.dtype:
            raise ValueError('Relative routing output differs from its native I/Q reference')
        parts, _, _, selection = model.parts(sample)
        endpoints = torch.stack(parts[:3], 1)
        selected = endpoints[torch.arange(len(sample), device=sample.device), selection]
        torch.testing.assert_close(complex_iq(output) if side == 'wisig' else output, selected, rtol=0, atol=0)
    folder = Path(rt['run_root']) / side
    proof = dict(status='SOURCE_FROZEN', dataset=side, code_commit=rt['code_commit'], parent=parent.RUN,
                 parent_code_commit=previous.PARENT_COMMIT, seed=SEED, fit_packets=len(fit), steps=STEPS,
                 anchor_index=anchor, anchor=BRANCHES[anchor], fit_pseudo_matches=hits.sum(0).tolist(),
                 relative_target_order=['harm', 'same', 'repair'], relative_target_counts=counts.tolist(),
                 harm_cost=LOSS_COST, minimum_advantage=MIN_GAIN, raw_protection=RAW_PRESERVATION_PROBABILITY,
                 relative_parameters=sum(item.numel() for item in model.relative.parameters()),
                 source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0,
                 preparation_seconds=prepared-started, fit_seconds=fitted-prepared)
    with (folder / 'relative.pt').open('xb') as out:
        torch.save(dict(proof=proof, relative=model.relative.state_dict()), out)
    write(folder / 'fit.json', proof)
    del clean, raw
    packets = joint.source_io.packet_arrays(source, held, side)
    views = {'clean': joint.source_io.unit_iq(packets), **previous.seven_views(packets, held, side, spawn_path)}
    ready = time.monotonic()
    results = freeze_screen(model, teacher, views, side)
    write(folder / 'screen.json', dict(status='SOURCE_SCREENED', dataset=side, code_commit=rt['code_commit'],
          source_role='U_s', packets=len(held), source_tx_reads=0, source_v_reads=0, target_reads=0,
          anchor=BRANCHES[anchor], screen_seed=SEED+1, views=results, decision=source_pass(results),
          simulation_seconds=ready-fitted, prediction_seconds=time.monotonic()-ready))
    print('UNIFIED_RELATIVE_SOURCE_SCREENED', side, flush=True)


def dispatch(runtime):
    root = joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    results = {side: read(root / side / 'screen.json') for side in GPUS}
    if any(result['status'] != 'SOURCE_SCREENED' or set(result['views']) != set(VIEWS)
           for result in results.values()):
        raise ValueError('Both seven-scene source comparisons must be complete')
    decision = {side: result['decision']['passes'] for side, result in results.items()}
    joint.training.write_atomic(root / 'state.json', dict(status='COMPLETE', source_pass=all(decision.values()),
                                                     decisions=decision, target_reads=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker'):
        command = commands.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker}[args.pop('action')](**args)
