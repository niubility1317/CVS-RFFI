"""Source-only paired margins and the fixed native clean readout."""

from pathlib import Path

import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_restoration.models import complex_iq, pair


BLIND_RELEASE = '20261125-phase1-wisig-dura-force-main-m2-r01-release'
BLIND_COMMIT = '5b78d952419d5ac5a2538115c97489ff767a2423'
BLIND_FIT = '20261125-phase1-wisig-dura-estimated-main-m2-r01'
BLIND_SOURCE = '20261019-phase1-reception-restoration-selfsup-manysig-m6-r02'


def pair_margin_loss(logits, soft_clean, baseline):
    """Repair each soft class ordering on its worse lawful paired source view."""
    target = soft_clean.detach()
    log_target = target.clamp_min(1.e-8).log()
    desired = (log_target.unsqueeze(-1) - log_target.unsqueeze(-2)).clamp(0., 1.)
    rival = baseline[:2].detach().softmax(-1).amax(0)
    weight = target.unsqueeze(-1) * rival.unsqueeze(-2) * desired

    recovered = logits[-1, :2]
    difference = recovered.unsqueeze(-1) - recovered.unsqueeze(-2)
    deficit = (desired - difference).relu().amax(0)
    loss_per_class = (weight * deficit).sum((0, 2)) / (weight.sum((0, 2)) + .05)
    return .25 * loss_per_class.mean()


class CleanReadout:
    """Replace only the existing zero-strength readout using its received IQ."""

    def __init__(self, cleaner):
        self.cleaner = cleaner

    def __call__(self, received, strength, ordinary):
        if self.cleaner is None:
            return ordinary
        mask = strength.reshape(len(received)) == 0.
        if not bool(mask.any()):
            return ordinary
        selected = received[mask]
        protected = self.cleaner(selected)
        if protected.shape != selected.shape or protected.dtype != selected.dtype:
            raise ValueError('The frozen clean branch must preserve native complex IQ')
        output = ordinary.clone()
        output[mask] = protected
        return output


def bind_clean_readout(rt):
    if rt['dataset'] == 'lora':
        return CleanReadout(None)
    if rt['dataset'] != 'wisig':
        raise ValueError('Unknown dataset for the native clean readout')

    project = Path(rt['project'])
    archive = project / 'releases' / BLIND_RELEASE
    frozen_root = project / 'runs' / BLIND_FIT
    source = project / 'runs' / BLIND_SOURCE / 'cache'
    identity = read(archive / 'runtime.json')
    if (identity['code_commit'], Path(identity['frozen_root']), Path(identity['source_root'])) != (
            BLIND_COMMIT, frozen_root, source):
        raise ValueError('Unexpected frozen Blind runtime or source cache')

    from experiments import pamf_lora_main, pamf_unrolled_restore

    model_package = archive / 'experiments' / 'pamf_lora_main'
    readout_package = archive / 'experiments' / 'pamf_unrolled_restore'
    pamf_lora_main.__path__.insert(0, str(model_package))
    pamf_unrolled_restore.__path__.insert(0, str(readout_package))
    try:
        from experiments.pamf_lora_main import dura_capacity
        from experiments.pamf_unrolled_restore import wisig_dura_estimated, wisig_dura_stress_fit

        for module, expected in ((dura_capacity, model_package), (wisig_dura_estimated, readout_package),
                                 (wisig_dura_stress_fit, readout_package)):
            if Path(module.__file__).resolve().parent != expected.resolve():
                raise ValueError('The clean readout must use its archived native model and waveform implementation')
        model, _ = wisig_dura_estimated.frozen_fit(frozen_root, 'blind')
    finally:
        pamf_unrolled_restore.__path__.remove(str(readout_package))
        pamf_lora_main.__path__.remove(str(model_package))

    def restore(received):
        waveform, _ = wisig_dura_stress_fit.restore(model, None, pair(received), None, force=True)
        return complex_iq(waveform)

    return CleanReadout(restore)
