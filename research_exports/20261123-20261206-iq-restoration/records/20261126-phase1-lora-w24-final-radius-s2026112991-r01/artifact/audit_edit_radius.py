"""Measure actual paired edit RMS on the two registered Full source scenes."""

import json
from pathlib import Path

import numpy as np
import torch

from experiments import pamf_lora_main
from experiments.cric_dura_comparison.io import read


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    project = Path.cwd().parent.parent
    run = '20261126-phase1-lora-w24-final-radius-s2026112991-r01'
    release = project / 'releases' / f'{run}-release'
    rt = read(release / 'runtime.json')
    root = Path(rt['run_root'])
    mark = read(root / 'full_native' / 'source-predictions.json')
    if (rt['third_prior'] != 'final-radius' or mark['status'] != 'PREDICTIONS_FROZEN'
            or mark['target_reads'] != 0 or mark['source_truth_reads'] != 0):
        raise ValueError('Expected finalized source-only Full prediction before diagnosis')
    pamf_lora_main.__path__.append(str(release / 'experiments' / 'pamf_lora_main'))
    from experiments.pamf_lora_main.full_packet_views import native, source_contract
    from experiments.pamf_lora_main.runner import activate
    from experiments.pamf_lora_main.w24_factor_audit import panel
    from experiments.pamf_lora_main.w24_formal import wide_delta
    from experiments.pamf_lora_main.w24_native_full import SOURCE
    from experiments.pamf_lora_main.w24_native_residual_source import paired_iq
    from experiments.pamf_lora_main.w24_third_prior import load_candidate
    from experiments.pamf_lora_main.w24_wide_transfer import load_restorer, received_aperture, training_runtime

    activate(rt)
    source = Path(rt['source_root'])
    contract = source_contract(source)
    _, tracker, _, _ = load_restorer(*training_runtime(rt), contract, 'cpu')
    names = ('radius_control', 'radius_adaptive')
    models = [load_candidate(root, contract, 'cpu', name)[0] for name in names]
    ix, rx, ids = panel(source, contract)
    if ids != mark['physical_ids'] or len(set(ids)) != 300:
        raise ValueError('Frozen source-panel IDs did not match')
    iq = native(source, 'V', contract['counts']['V'])[ix]
    jobs = [(int(k), SOURCE[int(receiver)], wave) for k, receiver, wave in zip(ix, rx, iq, strict=True)]
    results = {}
    for scene in ('clean', 'practical_low_urban'):
        measured = {name: [] for name in names}
        for start in range(0, len(jobs), 24):
            raw = np.stack([paired_iq(scene, row, full_only=True)[0] for row in jobs[start:start + 24]])
            observed = received_aperture(raw, 'cpu')
            power = observed[..., :384].square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
            for name, model in zip(names, models, strict=True):
                delta = wide_delta(model, tracker, observed)
                norm = .5 * (delta.square().mean(dim=(1, 2, 3)) / power).sqrt()
                measured[name].extend(norm.tolist())
        results[scene] = {
            name: dict(q10_q50_q90=np.quantile(values, [.1, .5, .9]).tolist(),
                       above_original_cap=sum(float(v) > .2751 for v in values))
            for name, values in measured.items()
        }
    print(json.dumps(dict(packets_each=len(jobs), target_reads=0, labels_read=0, measured=results)))


if __name__ == '__main__':
    main()
