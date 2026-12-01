"""Transport shared native MAP corrections in a smooth local phase frame."""

import argparse
from dataclasses import replace
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_learned_physical_gain as learned
from experiments.pamf_lora_main import unified_corrective_map as wave
from experiments.pamf_lora_main import unified_guarded_map as guarded
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.shared_first_prior_realgain import band_power, spectrum
from experiments.pamf_restoration.models import complex_iq, pair


RUN = f'20261201-phase1-unified-local-phase-map-s{wave.SEED}-r01'
MODULE = 'experiments.pamf_lora_main.unified_local_phase_map'
PANEL = replace(wave.PANEL, run_id=RUN, method='unified_local_phase_map',
                comparisons=('original_raw_protection', 'standard_pair_map', 'global_phase_same_weights'))
BLOCKS, CORRELATION_REGULARIZER = 8, .25


def local_phase_to(origin, target):
    """Estimate a smooth unit phasor with a global prior at low local coherence."""
    fallback = learned.phase_to(origin, target)
    length = origin.shape[-1]
    origin = origin.unflatten(-1, (BLOCKS, -1))
    target = target.unflatten(-1, (BLOCKS, -1))
    cross = (origin.conj()*target).mean(-1)
    norm = (origin.abs().square().mean(-1)*target.abs().square().mean(-1)).clamp_min(1e-24).sqrt()
    knots = cross/norm + CORRELATION_REGULARIZER*fallback
    # Interpolate the complex estimates before imposing unit magnitude.
    interpolated = complex_iq(F.interpolate(pair(knots), size=length, mode='linear', align_corners=False))
    magnitude = interpolated.abs()
    return torch.where(magnitude>1e-8, interpolated/magnitude.clamp_min(1e-8), fallback)


def local_coordinates(encoded):
    anchor, observed, scale, coarse, original, _, real_reference, features, variance, action = encoded
    phase = local_phase_to(original, anchor/scale)
    real_reference = real_reference*local_phase_to(real_reference, coarse)
    disagreement = band_power(spectrum(real_reference-original, min(1024, observed.shape[-1])),
                              packet_scale(observed).square())
    features = torch.cat((features[:, :2], disagreement[:, None], features[:, 3:]), 1)
    return anchor, observed, scale, coarse, original, phase, real_reference, features, variance, action


class UnifiedLocalPhaseMAP(wave.UnifiedCorrectiveMAP):
    def prepare(self, raw, *, include_reference=False):
        prepared = super().prepare(raw, include_reference=include_reference)
        if include_reference:
            encoded, original_route = prepared
            return local_coordinates(encoded), original_route
        return local_coordinates(prepared)


def fixed_proof(dataset):
    return dict(wave.fixed_proof(dataset), run_id=RUN, target_panel_seed=PANEL.seed,
                architecture='UnifiedLocalPhaseMAP', phase_blocks=BLOCKS,
                phase_global_regularizer=CORRELATION_REGULARIZER, target_exposure='same registered development panel',
                archived_same_packet_run=wave.RUN, reference_weights_used_in_training=False)


def bind(rt, dataset):
    project = Path(rt['project'])
    packets, ids = wave.source_data(rt, dataset)
    reader = wave.source_teacher(rt, dataset)
    model = UnifiedLocalPhaseMAP(wave.frozen_parent(project, dataset), wave.source_anchor(project, dataset)).to(DEVICE)
    wave.parity_smoke(model, as_complex(packets[np.asarray(ids[:2])]), dataset)
    return packets, ids, reader, model.prepare, model, model.recover


def archive_readouts(project, dataset):
    root = project/'runs'/wave.RUN
    wave.check_fields(read(root/'state.json'), dict(run_id=wave.RUN, status=base.COMPLETE,
        datasets=list(base.ROWS), views=list(base.VIEWS), target_truth_read=False),
        'Expected the original frozen development predictions')
    folder = root/dataset
    marker = read(folder/'frozen.json')
    count, _, batch = base.row_shape(dataset, wave.PANEL)
    modes = base.modes(dataset, wave.PANEL)
    expected = dict(status='PREDICTIONS_FROZEN', dataset=dataset, count=count, batch=batch,
                    modes=list(modes), views=list(base.VIEWS), controls_from=base.CONTROL, target_truth_read=False)
    if dataset=='wisig':
        expected['wisig_split'] = wave.PANEL.wisig_split
    wave.check_fields(marker, expected, 'Expected the same registered reference view and default-head output')
    columns = {'original_raw_protection':modes.index('original_raw_protection'),
               'standard_pair_map':modes.index(wave.PANEL.method)}
    with np.load(folder/'predictions.npz', allow_pickle=False) as archive:
        if set(archive.files)!={'ids', *base.VIEWS}:
            raise ValueError('Incomplete archived mode coverage')
        ids = archive['ids']
        if ids.shape!=(count,) or len(set(ids.tolist()))!=count:
            raise ValueError('Archived panel has repeated or incomplete IDs')
        matrices = {view:archive[view] for view in base.VIEWS}
        for matrix in matrices.values():
            base.validate_predictions(matrix, dataset, wave.PANEL)
        result = {name:{view:matrix[index] for view,matrix in matrices.items()}
                  for name,index in columns.items()}
    return wave.RUN, ids, result


@torch.no_grad()
def predict(rt, dataset):
    root = Path(rt['run_root'])
    for other in base.ROWS:
        wave.check_fields(read(root/'source'/other/'fit.json'), fixed_proof(other),
                          'Expected both local-phase source fits frozen before prediction')
    folder = root/'source'/dataset
    weights, proof = guarded.saved_state(folder, 'gain', 'fit.json', fixed_proof(dataset))
    packets, ids, reader, _, model, _ = bind(rt, dataset)
    model.load_state_dict(weights, strict=True)
    model.eval().requires_grad_(False)
    paired = dataset=='wisig'

    def restore(raw, *, diagnostic=True):
        if diagnostic:
            global_encoded = wave.UnifiedCorrectiveMAP.prepare(model, raw)
            return model.recover(*global_encoded), model.recover(*local_coordinates(global_encoded))
        result = model(pair(raw) if paired else raw)
        return (complex_iq(result) if paired else result,)

    sample = packets[np.asarray(ids[:2])]
    wave.measure(reader, lambda iq: restore(iq, diagnostic=False), sample, folder/'b1.json')
    lora_code = Path(rt['release_root'])/'code' if dataset=='lora' and rt.get('fast_lora') else None
    base.predict_on_panel(rt, dataset, PANEL, restore, reader, sample, proof['params'], lora_code=lora_code,
                          archived_comparisons=archive_readouts(Path(rt['project']), dataset))


def worker(runtime, dataset, phase):
    rt = read(runtime)
    if rt['run_id']!=RUN or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(rt['gpu_by_dataset'][dataset]):
        raise ValueError('Expected the preregistered local-phase worker')
    numerical_policy()
    if phase=='fit':
        wave.dualview.fit(rt, dataset, binder=bind, encoder=wave.encode, proof_factory=fixed_proof,
                          pair_policy=wave.correctable.pair_policy)
    else:
        predict(rt, dataset)


def dispatch(runtime):
    learned.dispatch_pipeline(runtime, (RUN,), MODULE)


def publish(repo, output, context, ssh_config, gpu, wisig_gpu):
    parents = (wave.PARENT, wave.ANCHOR, wave.RUN, *PANEL.exclude_wisig_runs)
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
