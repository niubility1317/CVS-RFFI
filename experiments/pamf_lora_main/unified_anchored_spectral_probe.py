"""Test phase-preserving amplitude contribution between the two frozen paths."""

import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import unified_relative_routing as relative
from experiments.pamf_lora_main.data import VIEWS
from experiments.pamf_lora_main.unified_inherited_fusion import RAW_PRESERVATION_PROBABILITY, rms
from experiments.pamf_restoration.models import complex_iq, pair


MODULE = 'experiments.pamf_lora_main.unified_anchored_spectral_probe'
RUN = '20261201-phase1-unified-anchored-spectral-source-s2026120221-r01'
SCREEN_SEED = 2026120222
ANCHOR_COMMIT = 'eeb7a104408f25f34be085dceec2f2f97f10b212'
GAINS = (.125, .25)
MODES = ('raw', 'anchor_protected', 'amplitude_125', 'amplitude_250')
GPUS, BATCH, previous, joint = relative.GPUS, relative.BATCH, relative.previous, relative.joint


def amplitude_parts(anchor, secondary):
    """Preserve anchor phase and transfer only a bounded normalized magnitude contrast."""
    spectrum = torch.fft.fft(anchor, norm='ortho')
    a = spectrum.abs() / rms(anchor)
    b = torch.fft.fft(secondary, norm='ortho').abs() / rms(secondary)
    contrast = (b-a) / (a+b+1.e-4)
    return spectrum, contrast


class AnchoredSpectralRestorer(nn.Module):
    def __init__(self, base, anchor):
        super().__init__()
        if anchor not in (1, 2):
            raise ValueError('Expected one of the two lawful frozen recovery branches')
        self.base = base
        self.anchor = anchor

    def waves(self, raw):
        parts = self.base.branches(raw)
        anchor, secondary = parts[self.anchor], parts[3-self.anchor]
        keep = self.base.gate(parts.features)[:, :1] >= RAW_PRESERVATION_PROBABILITY
        spectrum, contrast = amplitude_parts(anchor, secondary)
        corrected = (torch.fft.ifft(spectrum * (1. + strength * contrast), norm='ortho') for strength in GAINS)
        return (raw, torch.where(keep, raw, anchor), *(torch.where(keep, raw, value) for value in corrected))

    def forward(self, received, *, mode):
        if mode not in MODES[1:]:
            raise ValueError('Expected a preregistered native readout')
        if received.ndim == 3 and received.shape[1:] == (2,256) and received.dtype == torch.float32 and len(received):
            return pair(self.waves(complex_iq(received))[MODES.index(mode)])
        if received.ndim == 2 and received.shape[1] == 8192 and received.dtype == torch.complex64 and len(received):
            return self.waves(received)[MODES.index(mode)]
        raise ValueError('Expected native complex64 LoRa I/Q or FP32 WiSig I then Q')


def load_anchor(project, side):
    frozen = read(project / 'runs' / relative.RUN / side / 'fit.json')
    expected = dict(status='SOURCE_FROZEN', dataset=side, code_commit=ANCHOR_COMMIT,
                    parent=previous.parent.RUN, parent_code_commit=previous.PARENT_COMMIT,
                    fit_packets=2560, source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0)
    if any(frozen.get(k) != v for k, v in expected.items()):
        raise ValueError('Expected default branch selected from the registered lawful source fit')
    matches = frozen['fit_pseudo_matches']
    if len(matches) != len(relative.BRANCHES):
        raise ValueError('Incomplete fixed source branch comparison')
    anchor = 1 if matches[1] >= matches[2] else 2
    if frozen['anchor_index'] != anchor or frozen['anchor'] != relative.BRANCHES[anchor]:
        raise ValueError('Recovered branch differs from source selection')
    return anchor


@torch.no_grad()
def worker(runtime, side):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Expected the registered frozen phase-preserving worker')
    started = time.monotonic()
    project = Path(rt['project'])
    source, ids, spawn_path = joint.window_screen.source_with_spawn_path(rt, side)
    teacher = joint.source_teacher(rt, side)
    base = previous.load_model(project, side, torch.device('cuda'))
    model = AnchoredSpectralRestorer(base, load_anchor(project, side)).eval().requires_grad_(False)
    parent = previous.parent
    past = (parent.prior.SEED+1, parent.SEED+1, previous.SEED, previous.SEVEN_SEED, relative.SEED+1)
    _, held = parent.prior.stages.previous.partition(np.asarray(ids), followup_seed=SCREEN_SEED, excluded_screens=past)
    sample = joint.source_io.unit_iq(joint.source_io.packet_arrays(source, np.asarray(ids)[:2], side))
    native = pair(sample) if side == 'wisig' else sample
    checked = model.waves(sample)
    for mode, expected in zip(MODES[2:], checked[2:], strict=True):
        actual = model(native, mode=mode)
        if actual.shape != native.shape or actual.dtype != native.dtype:
            raise ValueError('Phase-preserving output differs from native IQ contract')
        torch.testing.assert_close(complex_iq(actual) if side == 'wisig' else actual, expected, rtol=0, atol=0)
    relative.predictions(teacher, *checked)
    print('UNIFIED_ANCHORED_SPECTRAL_REAL_SOURCE_SMOKE', side, 'PASS', flush=True)
    packets = joint.source_io.packet_arrays(source, held, side)
    views = {'clean': joint.source_io.unit_iq(packets), **previous.seven_views(packets, held, side, spawn_path)}
    prepared = time.monotonic()
    predictions = {}
    for view, x in views.items():
        predictions[view] = torch.cat([relative.predictions(teacher, *model.waves(part))
                                        for part in x.split(BATCH[side])])
        print('UNIFIED_ANCHORED_SPECTRAL_SOURCE_VIEW', side, view, len(x), flush=True)
    pseudo = predictions['clean'][:, 0]
    details = {}
    for view, values in predictions.items():
        hits = values == pseudo[:, None]
        control = hits[:, 1]
        pairs = {}
        for mode, candidate in zip(MODES[2:], hits[:, 2:].unbind(1), strict=True):
            repair, harm = int((candidate & ~control).sum()), int((~candidate & control).sum())
            pairs[mode] = dict(repaired=repair, harmed=harm, net=repair-harm)
        details[view] = dict(matches=dict(zip(MODES, hits.sum(0).tolist(), strict=True)), paired=pairs)
    write(Path(rt['run_root']) / side / 'screen.json', dict(status='SOURCE_SCREENED', dataset=side,
          anchor=relative.BRANCHES[model.anchor], run=RUN, code_commit=rt['code_commit'], packets=len(held),
          source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0, optimizer_steps=0,
          screen_seed=SCREEN_SEED, preparation_seconds=prepared-started,
          prediction_seconds=time.monotonic()-prepared, views=details))


def candidate(source_views, mode):
    differences = {name: result['paired'][mode]['net'] for name, result in source_views.items()}
    six = sum(differences[v] for v in VIEWS[1:])
    eligible = (six >= 2 and differences['clean'] >= 0 and differences['practical_low_urban'] >= 0
                and min(differences[v] for v in VIEWS[1:]) >= -2)
    return dict(practical_net=six, by_scene=differences, passes=eligible)


def dispatch(runtime):
    root = joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    evidence = {side: read(root / side / 'screen.json') for side in GPUS}
    if any(r['status'] != 'SOURCE_SCREENED' or set(r['views']) != set(VIEWS) for r in evidence.values()):
        raise ValueError('Both seven-view phase-preserving comparisons must be complete')
    matrix = {mode: {side: candidate(r['views'], mode) for side, r in evidence.items()} for mode in MODES[2:]}
    eligible = [mode for mode, rows in matrix.items() if all(x['passes'] for x in rows.values())]
    def score(mode):
        values = [row['practical_net'] for row in matrix[mode].values()]
        return min(values), sum(values)
    chosen = max(eligible, key=score, default=None)
    joint.training.write_atomic(root / 'state.json', dict(status='COMPLETE', source_pass=chosen is not None,
                                                         selected=chosen, matrix=matrix, target_reads=0))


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
