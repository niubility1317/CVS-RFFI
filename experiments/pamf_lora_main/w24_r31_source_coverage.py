"""Render a training-only second view with independent simulator conditions."""

import numpy as np

from .w24_factor_audit import trace_components
from .w24_r31_direction_dose_fit import NAMESPACE


COVERAGE_ARMS = {
    'native_coverage_receiver': 'receiver',
    'native_coverage_propagation': 'propagation',
    'native_coverage_joint': 'joint',
}
RECEIVER_SLOTS = 16
PROPAGATION_KEY = 'coverage-propagation-v1'


def receiver_session(scene, receiver, physical, stable_seed):
    slot = stable_seed(2026120871, NAMESPACE, scene, receiver, str(physical), 'source-hardware-slot') % RECEIVER_SLOTS
    return f'{NAMESPACE}/{receiver}/source-hardware/{slot}'


def coverage_views(scene, packet, *, coverage):
    """Return two observations paired with their own no-added-noise references."""
    from leo_practical.channel import stable_seed

    physical, receiver, wave = packet
    if scene == 'clean':
        return wave, wave, wave, wave

    parts = (NAMESPACE, scene, receiver, str(physical))
    primary, reference, _ = trace_components(wave, scene, receiver, physical, NAMESPACE)
    session = receiver_session(scene, receiver, physical, stable_seed) if coverage in ('receiver', 'joint') else None
    propagation = stable_seed(2026112207, *parts, PROPAGATION_KEY) if coverage in ('propagation', 'joint') else None
    # Keep the receiver's random drivers and second-view standard Gaussian draw
    # shared with the fixed-action control, conditional on the rendered link.
    _, second_reference, _, second = trace_components(wave, scene, receiver, physical, NAMESPACE,
                                                       redraw=1, receiver_session=session, propagation_seed=propagation)
    return primary, reference.astype(np.complex64), second, second_reference.astype(np.complex64)
