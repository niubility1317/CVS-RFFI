"""Enhance the verified native dual-branch restorer with corrective first MAP gain."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_correctable_prior_gain as correctable
from experiments.pamf_lora_main import shared_dualview_prior_gain as dualview
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_inline_prior_gain as inline
from experiments.pamf_lora_main import shared_learned_physical_gain as learned
from experiments.pamf_lora_main import shared_repair_margin_prior_gain as previous
from experiments.pamf_lora_main import shared_warm_prior_gain as r17
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_lora_main.shared_paired_regret import measure
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main.shared_scratch_train import source_data
from experiments.pamf_lora_main.unified_inherited_fusion import UnifiedInheritedFusion, route_iq
from experiments.pamf_restoration.models import complex_iq, pair


SEED = dualview.SEED
PANEL_SEED = 2026120321
RUN = f'20261201-phase1-unified-corrective-map-s{SEED}-r02'
MODULE = 'experiments.pamf_lora_main.unified_corrective_map'
PARENT = '20261201-phase1-unified-inherited-fusion-source-s2026120171-r02'
PARENT_COMMIT = '80c0c87dd90fe8cd7e5e8da592b452763a933fc1'
ANCHOR = '20261201-phase1-unified-relative-routing-source-s2026120211-r01'
ANCHOR_COMMIT = 'eeb7a104408f25f34be085dceec2f2f97f10b212'
PANEL = base.ScreenPanel(RUN, 'unified_corrective_map', PANEL_SEED, 'rtl_7', 200,
    exclude_wisig_runs=(previous.RUN,), wisig_rx='8-8', wisig_blind=5200, wisig_split='cross_both',
    comparisons=('original_raw_protection', 'ungained_corrective_map'))


def native_complex(received):
    if received.ndim==3:
        if received.shape[1:]!=(2, 256) or received.dtype!=torch.float32:
            raise ValueError('Expected native FP32 WiSig I/Q [B,2,256]')
        raw = complex_iq(received)
    else:
        if received.ndim!=2 or received.shape[-1]!=8192 or received.dtype!=torch.complex64:
            raise ValueError('Expected native complex64 LoRa IQ [B,8192]')
        raw = received
    if not len(raw):
        raise ValueError('Expected at least one native packet')
    return raw


class UnifiedCorrectiveMAP(nn.Module):
    """The same two recovery paths with a source-selected anchor and a learned MAP increment."""

    def __init__(self, inherited, anchor_index, *, update_factory=inline.InlinePriorGain):
        super().__init__()
        if anchor_index not in (1, 2):
            raise ValueError('Expected a source-selected native recovery branch')
        self.inherited = inherited.eval().requires_grad_(False)
        self.anchor_index = anchor_index
        self.update = update_factory(self.inherited.physical.priors[0])

    @property
    def prior(self):
        return self.update.prior

    @property
    def gain(self):
        return self.update.gain

    @torch.no_grad()
    def prepare(self, raw, *, include_reference=False):
        local, quality = self.inherited.packet(raw)
        physical = self.inherited.physical
        observed, _, coarse_iq, action, variance, scale = physical.measure(raw)
        coarse = complex_iq(coarse_iq)
        original = coarse
        for prior in physical.priors:
            original = r17.stage(prior, observed, coarse, original, variance, action)
        posterior = original*scale
        anchor = (local, posterior)[self.anchor_index-1]
        phase, local_reference, features = inline.anchor_features(
            anchor, observed, scale, coarse, original, local/scale, variance)
        encoded = (anchor, observed, scale, coarse, original, phase, local_reference, features, variance, action)
        if include_reference:
            old_features = self.inherited.branch_features(raw, local, posterior, variance, quality)
            weights = self.inherited.gate(old_features)
            old, _ = route_iq(raw, local, posterior, weights, 'raw_protection')
            return encoded, old
        return encoded

    def recover(self, *encoded, include_diagnostic=False):
        return self.update(self.inherited.physical.priors[1:], *encoded, include_diagnostic=include_diagnostic)

    def forward(self, received, *, include_diagnostic=False):
        paired = received.ndim==3
        raw = native_complex(received)
        if include_diagnostic:
            encoded, reference = self.prepare(raw, include_reference=True)
            values = (reference, *self.recover(*encoded, include_diagnostic=True))
            return tuple(pair(value) for value in values) if paired else values
        recovered = self.recover(*self.prepare(raw))
        return pair(recovered) if paired else recovered


def check_fields(actual, expected, error):
    if any(actual.get(key)!=value for key,value in expected.items()):
        raise ValueError(error)


def frozen_parent(project, dataset):
    folder = project/'runs'/PARENT/dataset
    proof = read(folder/'fit.json')
    check_fields(proof, dict(status='SOURCE_FROZEN', dataset=dataset, code_commit=PARENT_COMMIT,
        steps=760, fit_source_u=2560, frozen_branches=True, source_tx_reads=0, source_v_reads=0,
        target_reads=0, recognizer_trained=False), 'Expected the source-qualified official dual branches')
    checkpoint = torch.load(folder/'model.pt', weights_only=True, map_location='cpu')
    if checkpoint['proof']!=proof:
        raise ValueError('Inherited branch weights differ from the source proof')
    inherited = UnifiedInheritedFusion()
    inherited.load_state_dict(checkpoint['model'], strict=True)
    return inherited.to(DEVICE).eval().requires_grad_(False)


def source_anchor(project, dataset):
    proof = read(project/'runs'/ANCHOR/dataset/'fit.json')
    check_fields(proof, dict(status='SOURCE_FROZEN', dataset=dataset, code_commit=ANCHOR_COMMIT, parent=PARENT,
        parent_code_commit=PARENT_COMMIT, fit_packets=2560, source_role='U_s', source_tx_reads=0,
        source_v_reads=0, target_reads=0), 'Expected the official lawful source branch comparison')
    hits = proof['fit_pseudo_matches']
    if len(hits)!=3:
        raise ValueError('Expected counts for direct, local and posterior')
    selected = 1 if hits[1]>=hits[2] else 2
    if proof['anchor_index']!=selected or proof['anchor']!=('local', 'posterior')[selected-1]:
        raise ValueError('Source-selected anchor differs from its recorded comparison')
    return selected


def fixed_proof(dataset):
    return dict(correctable.fixed_proof(dataset), run_id=RUN, target_panel_seed=PANEL_SEED,
                architecture='UnifiedCorrectiveMAP',
                official_source_parent=PARENT, official_source_commit=PARENT_COMMIT,
                anchor_source_run=ANCHOR, anchor_source_commit=ANCHOR_COMMIT,
                initialization='official two native branches and fresh first R17 prior/gain correction')


@torch.no_grad()
def parity_smoke(model, source_iq, dataset):
    paired = dataset=='wisig'
    native = pair(source_iq) if paired else source_iq
    expected, local, posterior, _ = model.inherited(native, return_parts=True, routing='raw_protection')
    anchor = (local, posterior)[model.anchor_index-1]
    legacy, no_gain, final = model(native, include_diagnostic=True)
    for output in (legacy, no_gain, final):
        if output.shape!=native.shape or output.dtype!=native.dtype:
            raise ValueError('Expected native input and output to preserve the reference IQ layout')
    torch.testing.assert_close(legacy, expected, atol=3e-6, rtol=2e-5)
    torch.testing.assert_close(no_gain, anchor, atol=3e-6, rtol=2e-5)
    torch.testing.assert_close(final, anchor, atol=3e-6, rtol=2e-5)
    print('UNIFIED_NATIVE_SOURCE_PARITY', dataset, tuple(native.shape), str(native.dtype), 'PASS', flush=True)


def bind(rt, dataset, *, update_factory=inline.InlinePriorGain):
    project = Path(rt['project'])
    packets, ids = source_data(rt, dataset)
    reader = source_teacher(rt, dataset)
    model = UnifiedCorrectiveMAP(frozen_parent(project, dataset), source_anchor(project, dataset),
                                 update_factory=update_factory).to(DEVICE)
    parity_smoke(model, as_complex(packets[np.asarray(ids[:2])]), dataset)
    return packets, ids, reader, model.prepare, model, model.recover


def encode(received, prepare):
    return prepare(received)


def predict(rt, dataset, *, panel=PANEL, binder=bind, proof_factory=fixed_proof, archive_readouts=None):
    root = Path(rt['run_root'])
    for other in base.ROWS:
        check_fields(read(root/'source'/other/'fit.json'), proof_factory(other), 'Both new source weights must freeze')
    folder = root/'source'/dataset
    proof = read(folder/'fit.json')
    saved = torch.load(folder/'gain.pt', map_location=DEVICE, weights_only=True)
    if saved['proof']!=proof:
        raise ValueError('Candidate checkpoint does not match its fixed training record')
    packets, ids, reader, _, model, _ = binder(rt, dataset)
    model.load_state_dict(saved['weights'], strict=True)
    model.eval().requires_grad_(False)
    paired = dataset=='wisig'

    def restore(raw, *, diagnostic=True):
        if diagnostic:
            reads = model(pair(raw) if paired else raw, include_diagnostic=True)
            return tuple(complex_iq(value) for value in reads) if paired else reads
        result = model(pair(raw) if paired else raw)
        return (complex_iq(result) if paired else result,)

    sample = packets[np.asarray(ids[:2])]
    measure(reader, lambda iq: restore(iq, diagnostic=False), sample, folder/'b1.json')
    lora_code = Path(rt['release_root'])/'code' if dataset=='lora' and rt.get('fast_lora') else None
    archived = archive_readouts(Path(rt['project']), dataset) if archive_readouts is not None else None
    base.predict_on_panel(rt, dataset, panel, restore, reader, sample, proof['params'], lora_code=lora_code,
                          archived_comparisons=archived)


def worker(runtime, dataset, phase):
    rt = read(runtime)
    if rt['run_id']!=RUN or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(rt['gpu_by_dataset'][dataset]):
        raise ValueError('Expected a preregistered native dual-branch worker')
    numerical_policy()
    if phase=='fit':
        dualview.fit(rt, dataset, binder=bind, encoder=encode, proof_factory=fixed_proof,
                     pair_policy=correctable.pair_policy)
    else:
        predict(rt, dataset)


def dispatch(runtime):
    learned.dispatch_pipeline(runtime, (RUN,), MODULE)


def publish(repo, output, context, ssh_config, gpu, wisig_gpu):
    parents = (PARENT, ANCHOR, *PANEL.exclude_wisig_runs)
    learned.publish_pipeline(repo, output, context, ssh_config, gpu, RUN, MODULE, parents,
                             wisig_gpu=wisig_gpu, fast_lora=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('dispatch').add_argument('runtime', type=Path)
    row = sub.add_parser('worker')
    row.add_argument('runtime', type=Path)
    row.add_argument('dataset', choices=tuple(base.ROWS))
    row.add_argument('phase', choices=('fit', 'predict'))
    launch = sub.add_parser('publish')
    for option in ('repo', 'output', 'context', 'ssh-config'):
        launch.add_argument('--'+option, type=Path, required=True)
    for option in ('gpu', 'wisig-gpu'):
        launch.add_argument('--'+option, type=int, required=True)
    args = vars(parser.parse_args())
    {'dispatch':dispatch, 'worker':worker, 'publish':publish}[args.pop('command')](**args)


if __name__=='__main__':
    main()
