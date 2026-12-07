"""Prepare each fixed LoRa practical observation once for frozen predictors."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
from pathlib import Path
import sys

import numpy as np

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.data import TARGET, VIEWS
from experiments.pamf_lora_main.full_packet_data import LIMIT
from experiments.pamf_lora_main.full_packet_views import native, target_contract
from experiments.pamf_lora_main.lora_native_channel import channel_job
from experiments.pamf_lora_main.packet_data import PACKET_LEN


def identity(target, simulator):
    return dict(status='OBSERVATIONS_COMPLETE', target=str(target.resolve()),
                simulator=str(simulator.resolve()), receivers=list(TARGET), views=list(VIEWS[1:]),
                per_receiver=LIMIT, packet_samples=PACKET_LEN, target_truth_read=False)


def prepare(target, simulator, output, workers):
    if not (simulator / 'leo_practical' / 'channel.py').is_file():
        raise FileNotFoundError('Expected the registered practical channel code directory')
    target_contract(target)
    sys.path.insert(0, str(simulator.resolve()))
    try:
        from leo_practical import channel

        if Path(channel.__file__).resolve().parent.parent != simulator.resolve():
            raise ValueError('The imported channel differs from the registered simulator')
        output.mkdir(parents=True, exist_ok=False)
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            for receiver in TARGET:
                folder = output / receiver
                folder.mkdir()
                packets = native(target, receiver, LIMIT)
                for view in VIEWS[1:]:
                    rendered = pool.map(partial(channel_job, view, receiver), enumerate(packets), chunksize=8)
                    destination = folder / (view + '.npy')
                    pending = destination.with_suffix('.tmp')
                    with pending.open('xb') as stream:
                        np.save(stream, np.stack(list(rendered)), allow_pickle=False)
                    pending.replace(destination)
                    print('LORA_OBSERVATIONS_WRITTEN', receiver, view, flush=True)
        pending = output / '.complete.json.tmp'
        write(pending, identity(target, simulator))
        pending.replace(output / 'complete.json')
    finally:
        sys.path.pop(0)


def check(cache, target, simulator):
    if read(cache / 'complete.json') != identity(target, simulator):
        raise ValueError('Expected the complete registered LoRa practical observations')


def load_view(cache, receiver, view):
    values = np.load(cache / receiver / (view + '.npy'), mmap_mode='r', allow_pickle=False)
    if values.shape != (LIMIT, PACKET_LEN) or values.dtype != np.complex64:
        raise ValueError('Cached practical observations differ from the native LoRa contract')
    return values


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('target', 'simulator', 'output'):
        parser.add_argument('--' + field, required=True, type=Path)
    parser.add_argument('--workers', type=int, default=4)
    prepare(**vars(parser.parse_args()))
