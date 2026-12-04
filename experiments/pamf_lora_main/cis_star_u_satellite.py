"""Source-U-only satellite views needed by STAR B's paired-view loss."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from . import ra_author_pl as base
from . import ra_author_w24sat as w24
from .data import SOURCE
from .full_packet_views import native, source_contract

_PACKETS = None
_RECEIVERS = None


def _init(source_root, channel_code):
    global _PACKETS, _RECEIVERS
    sys.path.insert(0, str(channel_code))
    source = Path(source_root)
    contract = source_contract(source)
    _PACKETS = native(source, 'U_s', contract['counts']['U_s'])
    with np.load(source / 'U_s_metadata.npz', allow_pickle=False) as metadata:
        base.validate_metadata('U_s', metadata)
        _RECEIVERS = metadata['rx_i'].astype(np.int64)


def _one(task):
    index, slot = task
    return w24.native_w24_satellite(_PACKETS[index], w24.PRACTICAL[slot],
            SOURCE[int(_RECEIVERS[index])], index, 'star_b_u_sat_aug_source_2026112548_0')


def build(config):
    root = Path(config['run_root'])
    count = source_contract(Path(config['source_root']))['counts']['U_s']
    out = np.lib.format.open_memmap(root / 'U_s_satellite_raw.npy', mode='w+',
                                    dtype=np.complex64, shape=(count, 8192))
    slots = w24.scene_slots(count, 0)
    with ProcessPoolExecutor(max_workers=config['cpu_workers'], initializer=_init,
                             initargs=(config['source_root'], config['channel_code'])) as pool:
        for index, packet in enumerate(pool.map(_one, enumerate(slots), chunksize=12)):
            out[index] = packet
            if (index + 1) % 1000 == 0:
                print('STAR_U_SAT_CACHE', index + 1, '/', count, flush=True)
    out.flush()
    base._write(root / 'star_u_satellite_source.json', dict(status='SOURCE_READY', role='U_s',
                count=count, modes=list(w24.PRACTICAL), seed=w24.AUG_SEED,
                target_reads=0, U_truth_reads=0))
