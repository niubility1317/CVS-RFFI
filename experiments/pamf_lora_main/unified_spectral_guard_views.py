"""Stream later source-only views using the originally registered channel recipes."""

from functools import lru_cache
from pathlib import Path

import numpy as np


WISIG_LOCATION = 'data_caches/phase1_manysig_reference_20261019/source_cache'
LORA_NAMESPACE = '20261125-diagnostic-lora-w24-native-residual-source-s2026112559-r01'


def open_source(root, side):
    if side == 'lora':
        from experiments.pamf_lora_main.full_packet_views import source_contract, source_role
        contract = source_contract(root)
        iq, rx, ids, _ = source_role(root, contract, 'V')
        return iq, ids, rx, np.full(len(ids), 'unavailable')
    from experiments.pamf_restoration.data import IQSource
    source = IQSource(root, 'V')
    return source.iq, source.ids, source.rx, source.day


def select_rows(ids, previous):
    excluded = np.concatenate([np.asarray(x) for x in previous])
    if len(np.unique(excluded)) != len(excluded) or not np.isin(excluded, ids).all():
        raise ValueError('Expected distinct registered historical source panels')
    return np.flatnonzero(~np.isin(ids, excluded))


@lru_cache(maxsize=6)
def wisig_config(scene):
    from leo_practical.channel import Config
    return Config(fs_hz=25e6, fc_hz=2462e6, scenario=scene, processing_route='full',
                  mode='post_sync', equalization_enabled=False, reference_snr_db=30., boundary='reflect')


def render(side, packet, ix, pid, rx, day, scene):
    if side == 'lora':
        from experiments.pamf_lora_main.lora_native_channel import native_full_view
        return native_full_view(packet, scene, rx, ix, LORA_NAMESPACE)
    from leo_practical.channel import normalize_input
    z, _ = normalize_input(packet[0] + 1j * packet[1])
    clean = np.stack((z.real, z.imag)).astype(np.float32)
    if scene == 'clean':
        return clean
    from leo_practical.batch import apply_leo_practical_channel_batch
    received, _, _ = apply_leo_practical_channel_batch(
        clean[None], wisig_config(scene), seed=2026101901, sample_ids=[str(pid)],
        session_ids=[f'rx{rx}:day{day}:eq1'], realization_namespace='restoration/validation/draw0',
        receiver_seed=2026101902, normalize_input_rms=False, return_meta=False)
    return received[0]


_SOURCE = _SIDE = None


def initialize(root, side):
    global _SOURCE, _SIDE
    _SIDE = side
    _SOURCE = open_source(Path(root), side)


def render_chunk(task):
    scene, rows = task
    iq, ids, rx, days = _SOURCE
    return np.stack([render(_SIDE, iq[i], i, ids[i], rx[i], days[i], scene) for i in rows])
