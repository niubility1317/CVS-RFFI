"""Source-only panel and injected-noise scale controls for native DURA."""

import numpy as np


LEVEL_DB = (-6, -3, 0, 3, 6)
STEP_MULTIPLIER = 4
SCALE_ARMS = {
    'native_long_training': (1, False),
    'native_large_panel': (4, False),
    'native_large_noise_levels': (4, True),
    'native_peer_scalar': (4, True),
    'native_peer_fir': (4, True),
    'native_peer_legacy': (4, True),
    'native_noise_cross_aug': (4, True),
    'native_noise_cross_full': (4, True),
    'native_noise_cross_untouched': (4, True),
    'native_noise_cross_dual_band': (4, True),
    'native_trajectory_rollout': (4, True),
    'native_trajectory_replay': (4, True),
    'native_tangent_preserve': (4, True),
    'native_tangent_estimate': (4, True),
    'native_noise_law_scalar': (4, True),
    'native_noise_law_improper': (4, True),
    'native_wavelet_shape': (4, True),
    'native_wavelet_detail': (4, True),
    'native_wavelet_reliability': (4, True),
    'native_joint_direct': (4, True),
    'native_joint_precision': (4, True),
    'native_local_direction_bank': (4, True),
    'native_local_direction_free': (4, True),
    'native_regional_direction': (4, True),
    'native_regional_direction_balanced': (4, True),
    'native_boundary_direct': (4, True),
    'native_boundary_paired': (4, True),
    'native_boundary_oracle_supervision': (4, True),
    'native_packet_spectral': (4, True),
    'native_packet_spectral_noise': (4, True),
    'native_spectral_fixed_dose': (4, True),
    'native_spectral_fixed_dose_structure': (4, True),
    'native_spectral_bias_direct': (4, False),
    'native_spectral_bias_redraw': (4, False),
    'native_spectral_bias_mean': (4, False),
    'native_spectral_bias_mean_private': (4, False),
    'native_dose_refinement': (4, False),
}


def scale_settings(arm):
    if arm not in SCALE_ARMS:
        return None
    copies, vary_level = SCALE_ARMS[arm]
    return dict(panel_multiplier=copies, step_multiplier=STEP_MULTIPLIER,
                redraw_db=list(LEVEL_DB) if vary_level else [0])


def noise_offset_db(scene, packet):
    from leo_practical.channel import stable_seed

    physical, receiver, _ = packet
    index = stable_seed(2026120901, scene, receiver, str(physical), 'redraw-level') % len(LEVEL_DB)
    return LEVEL_DB[index]


def strength_views(scene, packet, *, draw):
    """Change the independent added noise at fixed signal, action, and AGC."""
    if scene == 'clean':
        return (packet[2],) * 3
    primary, reference, redraw = draw(scene, packet)
    offset = noise_offset_db(scene, packet)
    if offset == 0:
        return primary, reference, redraw
    gain = np.float32(10. ** (offset / 20.))
    return primary, reference, reference + gain * (redraw - reference)
