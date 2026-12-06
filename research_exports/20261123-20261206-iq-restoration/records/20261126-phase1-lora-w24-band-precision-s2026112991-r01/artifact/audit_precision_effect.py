"""Audit frozen parent tensors and receive-only precision on the source panel."""

import json
from pathlib import Path

import numpy as np
import torch

from experiments import pamf_lora_main
from experiments.cric_dura_comparison.io import read


@torch.no_grad()
def main():
    project = Path.cwd().parent.parent
    run = '20261126-phase1-lora-w24-band-precision-s2026112991-r01'
    release = project / 'releases' / f'{run}-release'
    runtime = read(release / 'runtime.json')
    root = Path(runtime['run_root'])
    proof = read(root / 'full_native' / 'source-predictions.json')
    if (runtime['third_prior'] != 'band-precision' or proof['status'] != 'PREDICTIONS_FROZEN'
            or proof['target_reads'] or proof['source_truth_reads']):
        raise ValueError('Expected frozen source-only Full predictions')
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

    activate(runtime)
    source = Path(runtime['source_root'])
    contract = source_contract(source)
    _, tracker, _, _ = load_restorer(*training_runtime(runtime), contract, 'cpu')
    parent, _ = load_parent(Path(runtime['source_parent']), contract, 'cpu')
    names = ('precision_shared', 'precision_resolved')
    models = [load_candidate(root, contract, 'cpu', arm)[0] for arm in names]
    parent_state = parent.state_dict()
    for model in models:
        state = model.state_dict()
        if any(not torch.equal(state[name], value) for name, value in parent_state.items()):
            raise ValueError('A fixed parent tensor changed')
    index, rx, ids = panel(source, contract)
    if proof['physical_ids'] != ids or len(set(ids)) != 300:
        raise ValueError('Expected the same original 300 Full source packets')
    iq = native(source, 'V', contract['counts']['V'])[index]
    packets = [(int(k), SOURCE[int(receiver)], waveform) for k, receiver, waveform in zip(index, rx, iq, strict=True)]

    measured = {}
    for scene in ('clean', 'practical_low_urban'):
        rows = {name: [] for name in names}
        for start in range(0, len(packets), 24):
            raw = np.stack([paired_iq(scene, row, full_only=True)[0] for row in packets[start:start + 24]])
            aperture = received_aperture(raw, 'cpu')
            y, _, quality, rms = coordinates(tracker, aperture[..., :384])
            edges = complex_iq(aperture[..., 384:])
            original = parent.propose(y, quality, rms, edges)[0][-1]
            power = (y * rms).abs().square().mean(dim=(1, 2)).clamp_min(1e-12)
            for name, model in zip(names, models, strict=True):
                observed_gains = []
                hook = model.band_precision.register_forward_hook(lambda _m, _a, v: observed_gains.append(v))
                try:
                    last = model.propose(y, quality, rms, edges)[0][-1]
                finally:
                    hook.remove()
                if len(observed_gains) != 1:
                    raise ValueError('Expected one weight per solve')
                mask = torch.fft.ifftshift(model.band_precision.band)
                gains = observed_gains[0][..., mask].log()
                amount = .5 * (((last - original) * rms).abs().square().mean(dim=(1, 2)) / power).sqrt()
                rows[name].extend(zip(amount.tolist(), gains.mean((1, 2)).exp().tolist(),
                                      gains.std(-1).mean(-1).tolist(), strict=True))
        measured[scene] = {name: dict(relative_output_rms_q10_q50_q90=np.quantile(values, [.1, .5, .9], axis=0)[:, 0].tolist(),
                                     geometric_gain_median=float(np.median(values, axis=0)[1]),
                                     within_band_log_gain_std_median=float(np.median(values, axis=0)[2]))
                           for name, values in rows.items()}
    print(json.dumps(dict(source_packets_per_scene=300, target_reads=0, labels_read=0, F_reads=0,
                          parent_exact=True, measured=measured)))


if __name__ == '__main__':
    main()
