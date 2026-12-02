"""Continuous native Full LoRa channel and its optional compiled state update."""

import numpy as np
from scipy.signal import lfilter

from experiments.pamf_lora_main.data import VIEWS
from experiments.pamf_lora_main.packet_data import PACKET_LEN
from experiments.pamf_lora_main.packet_physics import CONTEXT, channel, hardware


def advance_ar1(initial, pole, scale, innovations):
    """Return the pre-update state at each sample and the final state."""
    following, _ = lfilter((scale,), (1.,-pole), innovations, zi=[pole*initial])
    return np.r_[initial,following[:-1]], following[-1]


def native_full_view(packet, scene, receiver, physical_index, namespace, *, fast=False, hardware_receiver=None):
    """Process every recorded sample, with zeros only beyond the capture."""
    from leo_practical.channel import ChannelStream, normalize_input, stable_seed

    if scene == 'clean':
        return packet
    if scene not in VIEWS or packet.shape != (PACKET_LEN,):
        raise ValueError('Expected a registered Full scene and one native LoRa packet')
    normalized, _ = normalize_input(packet)
    cfg = channel(scene)
    delay = cfg.fractional_delay_half_length
    seed = stable_seed(2026112207, namespace, scene, receiver, str(physical_index))
    hardware_receiver = receiver if hardware_receiver is None else hardware_receiver
    stream = ChannelStream(cfg, seed, hardware(scene, f'{namespace}/{hardware_receiver}'))
    options = {'advance_ar1':advance_ar1} if fast else {}
    received, meta = stream.process(np.pad(normalized, (0, delay)),
                                    preceding_context=np.zeros(CONTEXT, dtype=normalized.dtype), **options)
    if (meta['boundary'] != 'provided_context' or meta['channel_equalization_applied']
            or meta['numerical_filter_latency_samples'] != delay):
        raise ValueError('Full practical alignment or receive-side settings differ')
    packet = received[delay:delay + PACKET_LEN]
    if packet.shape != (PACKET_LEN,) or not np.isfinite(packet).all():
        raise ValueError('Incomplete native Full practical observation')
    return packet.astype(np.complex64, copy=False)


def channel_job(scene, receiver, item, *, fast=False):
    index, packet = item
    return native_full_view(packet, scene, receiver, index, 'target', fast=fast)
