"""The deterministic full-rate receive simulator for native LoRa tests."""

import numpy as np

from experiments.pamf_lora_main.data import VIEWS
from experiments.pamf_lora_main.packet_data import PACKET_LEN
from experiments.pamf_lora_main.packet_physics import CONTEXT, channel, hardware


def native_full_view(packet, scene, receiver, physical_index, namespace, *, include_signal=False):
    """Process every recorded sample, with zeros only beyond the capture."""
    from leo_practical.channel import ChannelStream, normalize_input, stable_seed

    if scene == 'clean':
        return (packet, packet) if include_signal else packet
    if scene not in VIEWS or packet.shape != (PACKET_LEN,):
        raise ValueError('Expected a registered Full scene and one native LoRa packet')
    normalized, _ = normalize_input(packet)
    cfg = channel(scene)
    delay = cfg.fractional_delay_half_length
    seed = stable_seed(2026112207, namespace, scene, receiver, str(physical_index))
    stream = ChannelStream(cfg, seed, hardware(scene, f'{namespace}/{receiver}'))
    received, meta, *traces = stream.process(
        np.pad(normalized, (0, delay)),
        preceding_context=np.zeros(CONTEXT, dtype=normalized.dtype),
        return_traces=include_signal,
    )
    if (meta['boundary'] != 'provided_context' or meta['channel_equalization_applied']
            or meta['numerical_filter_latency_samples'] != delay):
        raise ValueError('Full practical alignment or receive-side settings differ')
    packet = received[delay:delay + PACKET_LEN]
    if packet.shape != (PACKET_LEN,) or not np.isfinite(packet).all():
        raise ValueError('Incomplete native Full practical observation')
    if include_signal:
        from experiments.pamf_lora_main.independent_relative_map_components import split_added_noise

        signal = split_added_noise(received, meta, traces[0])[delay:delay + PACKET_LEN]
        return packet.astype(np.complex64, copy=False), signal
    return packet.astype(np.complex64, copy=False)


def channel_job(scene, receiver, item):
    index, packet = item
    return native_full_view(packet, scene, receiver, index, 'target')
