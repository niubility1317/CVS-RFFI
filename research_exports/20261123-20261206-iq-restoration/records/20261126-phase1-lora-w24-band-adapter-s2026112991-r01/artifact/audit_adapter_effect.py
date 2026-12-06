"""Verify the frozen parent and measure actual output changes without labels."""

from importlib import import_module
import json
from pathlib import Path

import numpy as np
import torch

from experiments import pamf_lora_main
from experiments.cric_dura_comparison.io import read


@torch.no_grad()
def main():
    project = Path.cwd().parent.parent
    run = '20261126-phase1-lora-w24-band-adapter-s2026112991-r01'
    release = project / 'releases' / f'{run}-release'
    rt = read(release / 'runtime.json')
    root = Path(rt['run_root'])
    mark = read(root / 'full_native' / 'source-predictions.json')
    if (rt['third_prior'] != 'band-adapter' or mark['status'] != 'PREDICTIONS_FROZEN'
            or mark['target_reads'] != 0 or mark['source_truth_reads'] != 0):
        raise ValueError('Expected source-only Full predictions')
    pamf_lora_main.__path__.append(str(release / 'experiments' / 'pamf_lora_main'))
    from experiments.pamf_lora_main.dura_repair import complex_iq
    from experiments.pamf_lora_main.full_packet_views import native, source_contract
    from experiments.pamf_lora_main.joint_unroll_source import coordinates
    from experiments.pamf_lora_main.runner import activate
    from experiments.pamf_lora_main.w24_factor_audit import panel
    from experiments.pamf_lora_main.w24_native_full import SOURCE
    from experiments.pamf_lora_main.w24_native_residual_source import paired_iq
    from experiments.pamf_lora_main.w24_outer_objective_source import load_candidate as load_parent
    from experiments.pamf_lora_main.w24_third_prior import load_candidate
    from experiments.pamf_lora_main.w24_wide_transfer import load_restorer, received_aperture, training_runtime

    activate(rt)
    source = Path(rt['source_root'])
    contract = source_contract(source)
    _, track, _, _ = load_restorer(*training_runtime(rt), contract, 'cpu')
    parent, _ = load_parent(Path(rt['source_parent']), contract, 'cpu')
    names = ('band_adapter_time', 'band_adapter_frequency')
    models = [load_candidate(root, contract, 'cpu', name)[0] for name in names]
    original = parent.state_dict()
    for model in models:
        state = model.state_dict()
        if not all(torch.equal(state[key], value) for key, value in original.items()):
            raise ValueError('Parent tensors changed')
    package = parent.__class__.__module__.rpartition('.')[0]
    capacity = import_module('.dura_capacity', package)
    solve = capacity.map_two
    captured = []

    def capture(action, observed, current, prior, variance, residual=None):
        captured.append(prior)
        return solve(action, observed, current, prior, variance, residual)

    def forward(model, y, quality, rms, edges):
        captured.clear()
        try:
            capacity.map_two = capture
            last = model.propose(y, quality, rms, edges)[0][-1]
        finally:
            capacity.map_two = solve
        if len(captured) != 2:
            raise RuntimeError('Expected exactly the two archived MAP stages')
        return last, captured[-1]
    ix, rx, ids = panel(source, contract)
    if ids != mark['physical_ids'] or len(set(ids)) != 300:
        raise ValueError('Frozen source-panel IDs did not match')
    iq = native(source, 'V', contract['counts']['V'])[ix]
    jobs = [(int(k), SOURCE[int(r)], wave) for k, r, wave in zip(ix, rx, iq, strict=True)]
    results = {}
    for scene in ('clean', 'practical_low_urban'):
        amounts = {name: [] for name in names}
        band_fraction = {name: [] for name in names}
        before = {name: [] for name in names}
        for start in range(0, len(jobs), 24):
            raw = np.stack([paired_iq(scene, row, full_only=True)[0] for row in jobs[start:start + 24]])
            observed = received_aperture(raw, 'cpu')
            y, _, quality, rms = coordinates(track, observed[..., :384])
            edges = complex_iq(observed[..., 384:])
            initial, original_prior = forward(parent, y, quality, rms, edges)
            obs_power = (y * rms).abs().square().mean(dim=(1, 2)).clamp_min(1e-12)
            for name, model in zip(names, models, strict=True):
                final, changed_prior = forward(model, y, quality, rms, edges)
                edit = .5 * (final - initial) * rms
                prior_edit = .5 * (changed_prior - original_prior) * rms
                specific = torch.fft.fft(edit, norm='ortho').abs().square()
                fraction = (specific[..., model.band_adapter.band].sum(dim=(1, 2))
                            / specific.sum(dim=(1, 2)).clamp_min(1e-12))
                amounts[name].extend((edit.abs().square().mean(dim=(1, 2)) / obs_power).sqrt().tolist())
                before[name].extend((prior_edit.abs().square().mean(dim=(1, 2)) / obs_power).sqrt().tolist())
                band_fraction[name].extend(fraction.tolist())
        results[scene] = {
            name: dict(half_delta_rms_q10_q50_q90=np.quantile(amounts[name], [.1, .5, .9]).tolist(),
                       half_scaled_prior_delta_rms_median=float(np.median(before[name])),
                       band_fraction_median=float(np.median(band_fraction[name])))
            for name in names
        }
    print(json.dumps(dict(packets_each=len(jobs), target_reads=0, F_reads=0, labels_read=0,
                          fixed_parent_exact=True, measured=results)))


if __name__ == '__main__':
    main()
