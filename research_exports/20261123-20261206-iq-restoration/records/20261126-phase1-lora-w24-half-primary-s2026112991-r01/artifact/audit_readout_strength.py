"""Measure relative half-edit strength of the matched frozen W24 continuation."""

import json
from pathlib import Path

import numpy as np
import torch

from experiments import pamf_lora_main
from experiments.cric_dura_comparison.io import read


@torch.no_grad()
def main():
    project = Path.cwd().parent.parent
    release = project / 'releases' / '20261126-phase1-lora-w24-half-primary-s2026112991-r01-release'
    rt = read(release / 'runtime.json')
    root = Path(rt['run_root'])
    proof = read(root / 'full_native' / 'source-predictions.json')
    if rt['third_prior'] != 'half-primary' or proof['status'] != 'PREDICTIONS_FROZEN' or proof['target_reads']:
        raise ValueError('Expected the frozen source-only Full matrix')
    pamf_lora_main.__path__.append(str(release / 'experiments' / 'pamf_lora_main'))
    from experiments.pamf_lora_main.full_packet_views import native, source_contract
    from experiments.pamf_lora_main.runner import activate
    from experiments.pamf_lora_main.w24_factor_audit import panel
    from experiments.pamf_lora_main.w24_formal import wide_delta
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
    models = {'outer_parent_half': parent}
    models.update({name: load_candidate(root, contract, 'cpu', name)[0]
                   for name in ('half_aux_control', 'half_primary')})
    index, rx, ids = panel(source, contract)
    if ids != proof['physical_ids'] or len(set(ids)) != 300:
        raise ValueError('Expected the same 300 Full source IDs')
    iq = native(source, 'V', contract['counts']['V'])[index]
    jobs = [(int(k), SOURCE[int(r)], wave) for k, r, wave in zip(index, rx, iq, strict=True)]
    scenes = {}
    for scene in ('clean', 'practical_low_urban'):
        strength = {name: [] for name in models}
        for start in range(0, len(jobs), 24):
            sample = np.stack([paired_iq(scene, row, full_only=True)[0] for row in jobs[start:start + 24]])
            observed = received_aperture(sample, 'cpu')
            power = observed[..., :384].square().mean((1, 2, 3)).clamp_min(1e-12)
            for name, model in models.items():
                delta = wide_delta(model, track, observed)
                rms = .5 * (delta.square().mean((1, 2, 3)) / power).sqrt()
                strength[name].extend(rms.tolist())
        scenes[scene] = {name: dict(relative_rms_q10_q50_q90=np.quantile(values, [.1, .5, .9]).tolist(),
                                    near_limit_95pct=sum(float(x) >= .95 * .275 for x in values))
                         for name, values in strength.items()}
    print(json.dumps(dict(n_per_scene=300, F_reads=0, label_reads=0, target_reads=0, results=scenes)))


if __name__ == '__main__':
    main()
