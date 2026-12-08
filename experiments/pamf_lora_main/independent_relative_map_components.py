"""Trace only the additive noise injected into each legal source simulation."""

import numpy as np

from experiments.pamf_lora_main import unified_phase_feedback_source_probe as source_probe
from experiments.pamf_lora_main.lora_native_channel import native_full_view


SESSION = 'synthetic-source-u'


def split_added_noise(received, metadata, traces):
    """Recover the same receive-coordinate signal before adding simulator noise."""
    signal = traces['pre_agc_signal']
    noise = traces['pre_agc_noise']
    gain = 10. ** (metadata['agc_gain_db'] / 20.)
    replay = ((signal + noise) * gain).astype(received.dtype)
    if not np.array_equal(received, replay):
        raise ValueError('Source trace does not reproduce the registered received IQ')
    return (gain * signal).astype(received.dtype)


def practical_components(packets, ids, dataset, scene):
    """Return the unchanged source view and its own post-AGC signal contribution."""
    if dataset == 'lora':
        observations = [
            native_full_view(packet, scene, SESSION, int(index), source_probe.RUN, include_signal=True)
            for packet, index in zip(packets, ids, strict=True)
        ]
    elif dataset == 'wisig':
        from leo_practical.channel import Config, receiver_for_session, stable_seed
        from leo_practical.residual import ResidualChannel

        config = Config(fs_hz=25e6, fc_hz=2462e6, scenario=scene, processing_route='residual',
                        mode='post_sync', equalization_enabled=False, reference_snr_db=30.,
                        boundary='reflect')
        hardware = receiver_for_session(config, 2026101902, SESSION)
        namespace = f'restoration/{source_probe.RUN}/draw0'
        observations = []
        for packet, index in zip(packets, ids, strict=True):
            seed = stable_seed(source_probe.AUGMENTATION_SEED, namespace, scene, f'source-u-{int(index)}')
            channel = ResidualChannel(config, seed, hardware)
            received, metadata, traces = channel.process(packet, return_traces=True)
            observations.append((received, split_added_noise(received, metadata, traces)))
    else:
        raise ValueError('Source components require LoRa or WiSig')

    received, signal = zip(*observations, strict=True)
    return np.stack(received), np.stack(signal)


def source_component_smoke(packets, ids, dataset):
    received, signal = practical_components(packets, ids, dataset, 'practical_low_urban')
    registered = source_probe.practical_observations(packets, ids, dataset, 'practical_low_urban')
    if not np.array_equal(received, registered) or not np.isfinite(signal).all():
        raise ValueError('Source component simulation changed the registered observation')
    if not np.all(np.mean(np.abs(received - signal)**2, axis=-1) > 0.):
        raise ValueError('The low-urban source smoke must include added noise')
