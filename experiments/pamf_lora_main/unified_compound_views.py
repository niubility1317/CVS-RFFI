"""Retrain the shared corrective MAP with independent compound source impairments."""

import argparse
import copy
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_learned_physical_gain as learned
from experiments.pamf_lora_main import unified_action_refinement as previous
from experiments.pamf_lora_main import unified_corrective_map as wave
from experiments.pamf_lora_main import unified_guarded_map as guarded
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.shared_practical_urban_run import lora_cpu_iq
from experiments.pamf_restoration.models import complex_iq, pair


RUN = f'20261201-phase1-unified-compound-views-s{wave.SEED}-r01'
MODULE = 'experiments.pamf_lora_main.unified_compound_views'
PANEL = base.ScreenPanel(RUN, 'unified_compound_views', 2026120401, 'rtl_3', 200,
    exclude_wisig_runs=(*previous.PANEL.exclude_wisig_runs, previous.RUN), wisig_rx='8-8',
    wisig_blind=5200, wisig_split='cross_both',
    comparisons=('original_raw_protection', 'standard_pair_map', 'compound_map_unit_gain'))
LENGTHS = {'lora': 8192, 'wisig': 256}
DELAYS = (1, 3, 8, 21)
IDENTITY_RATE = .125


def compound_pair(raw, generator):
    clean = raw/packet_scale(raw)
    batch, length = clean.shape
    options = dict(device=clean.device, dtype=clean.real.dtype, generator=generator)
    draw = torch.rand((batch, 5), **options)
    time = torch.linspace(-.5, .5, length, device=clean.device, dtype=clean.real.dtype)
    positions = torch.arange(length, device=clean.device)
    delays = positions.new_tensor(DELAYS)
    shifted = (positions[None, :] - delays[:, None]).abs()
    direct_knots = .6 + .8*torch.rand((batch, 1, 5), **options)
    envelope = F.interpolate(direct_knots, size=length, mode='linear', align_corners=True)[:, 0]
    echo_ends = (.26/math.sqrt(len(DELAYS)))*torch.randn(
        (batch, len(DELAYS), 2), device=clean.device, dtype=clean.dtype, generator=generator)
    mix = time+.5
    taps = (1-mix)*echo_ends[:, :, :1] + mix*echo_ends[:, :, 1:]
    echo = (taps*clean[:, shifted]).sum(1)
    phase = (1.6*(draw[:, 1:2]-.5) + 2*math.pi*(4*(draw[:, 2:3]-.5)*time
             + 1.3*(draw[:, 3:4]-.5)*(time.square()-1/12)))
    signal = (envelope*clean+echo)*torch.polar(torch.ones_like(phase), phase)
    noise = torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=generator)
    colored = noise + (.25+.55*draw[:, 4:5])*noise[:, shifted[0]] + .25j*noise[:, shifted[2]]
    snr_db = -6+26*torch.rand((batch, 1), **options)
    observed = signal + colored/packet_scale(colored)*packet_scale(signal)*10**(-snr_db/20)
    quiet = draw[:, :1]<IDENTITY_RATE
    observed = torch.where(quiet, clean, observed)
    scale = packet_scale(observed)
    return clean/scale, observed/scale, quiet[:, 0]


@torch.no_grad()
def compound_source_views(packets, ids, dataset, *, count, seed):
    positions = np.random.default_rng(seed).choice(ids, count, replace=False)
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    clean = np.empty((len(positions), LENGTHS[dataset]), dtype=np.complex64)
    received = np.empty_like(clean)
    quiet = np.empty(len(positions), dtype=np.bool_)
    for start in range(0, len(positions), 32):
        rows = slice(start, start+32)
        reference, signal, identity = compound_pair(as_complex(packets[positions[rows]]), generator)
        clean[rows], received[rows] = lora_cpu_iq(reference), lora_cpu_iq(signal)
        quiet[rows] = identity.cpu().tolist()
    print('UNIFIED_COMPOUND_SOURCE_VIEW', dataset, len(positions), int(quiet.sum()), flush=True)
    return clean, received, quiet, positions


def fixed_proof(dataset):
    return dict(wave.fixed_proof(dataset), run_id=RUN, target_panel_seed=PANEL.seed,
                second_source_simulation='independent generic time-varying echoes, curved phase and colored noise',
                compound_delays=list(DELAYS), compound_identity_probability=IDENTITY_RATE,
                compound_snr_db=[-6, 20], reference_training_run=wave.RUN,
                reference_weights_used_in_training=False)


@torch.no_grad()
def predict(rt, dataset, *, panel=PANEL, proof_factory=fixed_proof):
    root, project = Path(rt['run_root']), Path(rt['project'])
    for other in base.ROWS:
        wave.check_fields(read(root/'source'/other/'fit.json'), proof_factory(other),
                          'Expected both new source fits frozen before prediction')
    folder = root/'source'/dataset
    weights, proof = guarded.saved_state(folder, 'gain', 'fit.json', proof_factory(dataset))
    reference_folder = project/'runs'/wave.RUN/'source'/dataset
    reference_weights, _ = guarded.saved_state(reference_folder, 'gain', 'fit.json', wave.fixed_proof(dataset))
    if not np.array_equal(np.load(folder/'source_positions.npy', allow_pickle=False),
                          np.load(reference_folder/'source_positions.npy', allow_pickle=False)):
        raise ValueError('Reference and candidate fits must use identical source positions')
    keys = tuple(key for key in weights if key.startswith('inherited.'))
    if not keys or any(not torch.equal(weights[key], reference_weights[key]) for key in keys):
        raise ValueError('Reference and candidate fits must use identical frozen native branches')
    packets, ids, reader, _, model, _ = wave.bind(rt, dataset)
    model.load_state_dict(weights, strict=True)
    model.eval().requires_grad_(False)
    standard = copy.deepcopy(model.update)
    standard.load_state_dict({key.removeprefix('update.'):value for key, value in reference_weights.items()
                              if key.startswith('update.')}, strict=True)
    tail = model.inherited.physical.priors[1:]
    paired = dataset=='wisig'

    def restore(raw, *, diagnostic=True):
        if diagnostic:
            encoded, original = model.prepare(raw, include_reference=True)
            baseline = standard(tail, *encoded)
            unit, candidate = model.recover(*encoded, include_diagnostic=True)
            return original, baseline, unit, candidate
        result = model(pair(raw) if paired else raw)
        return (complex_iq(result) if paired else result,)

    sample = packets[np.asarray(ids[:2])]
    wave.measure(reader, lambda iq: restore(iq, diagnostic=False), sample, folder/'b1.json')
    lora_code = Path(rt['release_root'])/'code' if dataset=='lora' and rt.get('fast_lora') else None
    base.predict_on_panel(rt, dataset, panel, restore, reader, sample, proof['params'], lora_code=lora_code)


def worker(runtime, dataset, phase):
    rt = read(runtime)
    if rt['run_id']!=RUN or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(rt['gpu_by_dataset'][dataset]):
        raise ValueError('Expected the preregistered compound-source worker')
    numerical_policy()
    if phase=='fit':
        wave.dualview.fit(rt, dataset, binder=wave.bind, encoder=wave.encode, proof_factory=fixed_proof,
                         pair_policy=wave.correctable.pair_policy, second_source_views=compound_source_views)
    else:
        predict(rt, dataset)


def dispatch(runtime):
    learned.dispatch_pipeline(runtime, (RUN,), MODULE)


def publish(repo, output, context, ssh_config, gpu, wisig_gpu):
    parents = (wave.PARENT, wave.ANCHOR, *PANEL.exclude_wisig_runs)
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
