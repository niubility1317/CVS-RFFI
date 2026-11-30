"""Prepare hidden-label LoRa source pairs with the registered native Full channel."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from experiments.cric_dura_comparison.bootstrap import activate
from experiments.pamf_lora_main.data import SOURCE, VIEWS
from experiments.pamf_lora_main.full_packet_views import source_contract, source_role
from experiments.pamf_lora_main.w24_native_full import DATA_RUN, native_full_view


SOURCE_SCENES = VIEWS[1:]
SOURCE_NAMESPACE = 'lora-paired-clean-source-v1'


def lora_source_views(rt, seed, *, smoke=False):
    """Return unit-RMS clean IQ, six paired Full observations, and receiver indices.

    Clean IQ uses the same input normalization as the simulator. Each observation
    keeps the simulator's receive-side scale so callers can normalize the pair
    together if needed. The only loaded data role is the registered source U_s.
    """
    activate(rt)
    from leo_practical.channel import normalize_input

    root = rt.get('native_source_root')
    if root is None:
        root = Path(rt['project']) / 'releases' / f'{DATA_RUN}-release' / 'data' / 'source'
    root = Path(root)
    packets, receivers, physical_ids, _ = source_role(root, source_contract(root), 'U_s')
    per_receiver = 1 if smoke else 120
    rng = np.random.default_rng(seed)
    rows = np.concatenate([
        np.sort(rng.choice(np.flatnonzero(receivers == rx), per_receiver, replace=False))
        for rx in SOURCE
    ])
    groups = np.repeat(np.arange(len(SOURCE), dtype=np.int64), per_receiver)
    clean = np.empty((len(rows), packets.shape[-1]), dtype=np.complex64)
    for i, row in enumerate(rows):
        clean[i] = normalize_input(packets[row])[0]

    views = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for scene in SOURCE_SCENES:
            def receive(row):
                return native_full_view(packets[row], scene, str(receivers[row]),
                                        str(physical_ids[row]), SOURCE_NAMESPACE)

            view = np.empty_like(clean)
            for i, received in enumerate(pool.map(receive, rows)):
                view[i] = received
            views.append(view)
            print('LORA_FULL_SOURCE_VIEW', scene, len(rows), flush=True)
    return clean, views, groups
