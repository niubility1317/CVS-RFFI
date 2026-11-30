"""Screen an additional received-IQ direction while preserving the paired source recipe."""

from contextlib import contextmanager

from experiments.pamf_lora_main import shared_spectral_retention as base


RUN = '20261130-phase1-shared-measured-innovation-train-s2026113031-r01'
SCREEN = '20261130-phase1-shared-measured-innovation-pilot-s2026113031-r01'
MODULE = 'experiments.pamf_lora_main.shared_measured_innovation'
retention_proof = base.fixed_proof


class MeasuredInnovationRetention(base.SpectralRetention):
    def __init__(self):
        super().__init__(measured_direction=True)


def fixed_proof(dataset):
    return dict(retention_proof(dataset), extra_direction='received residual orthogonal to proposal per FFT block',
                extra_gain_initialization='zero output', joint_correction_radius=base.RADIUS)


@contextmanager
def measured_scope():
    settings = dict(RUN=RUN, SCREEN=SCREEN, MODULE=MODULE,
                    SpectralRetention=MeasuredInnovationRetention, fixed_proof=fixed_proof)
    previous = {name: getattr(base, name) for name in settings}
    try:
        for name, value in settings.items():
            setattr(base, name, value)
        yield
    finally:
        for name, value in previous.items():
            setattr(base, name, value)


if __name__ == '__main__':
    with measured_scope():
        base.main()
