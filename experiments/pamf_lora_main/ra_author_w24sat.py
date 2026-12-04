"""LoRa author network with W24's labeled-source Full satellite augmentation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from . import ra_author_pl as base
from .data import SOURCE, VIEWS
from .full_packet_views import native, source_contract

RUN = '20261204-phase1-lora-author-w24sat-pl-m3-r01'
PL_THRESHOLD = 0.8
AUG_SEED = 2026112548
PRACTICAL = tuple(view for view in VIEWS if view != 'clean')
CACHE_NAME = 'L_s_satellite_raw.npy'
_WORKER_PACKETS = None
_WORKER_RECEIVERS = None


def scene_slots(count, draw):
    return np.random.default_rng([AUG_SEED, draw]).permutation(np.arange(count) % len(PRACTICAL))


def native_w24_satellite(packet, scene, receiver, physical_index, namespace):
    from leo_practical.channel import ChannelStream, normalize_input, stable_seed
    from .packet_physics import CONTEXT, channel, hardware

    if scene not in PRACTICAL or packet.shape != (8192,):
        raise ValueError('Expected one native LoRa packet and a W24 practical scene')
    normalized, _ = normalize_input(packet)
    cfg = channel(scene)
    delay = cfg.fractional_delay_half_length
    seed = stable_seed(2026112207, namespace, scene, receiver, str(physical_index))
    stream = ChannelStream(cfg, seed, hardware(scene, f'{namespace}/{receiver}'))
    received, meta = stream.process(np.pad(normalized, (0, delay)),
                                    preceding_context=np.zeros(CONTEXT, dtype=normalized.dtype))
    if (meta['boundary'] != 'provided_context' or meta['channel_equalization_applied']
            or meta['numerical_filter_latency_samples'] != delay):
        raise ValueError('W24 full native channel settings differ')
    out = received[delay:delay + 8192]
    if out.shape != (8192,) or not np.isfinite(out).all():
        raise ValueError('Invalid W24 satellite-augmented packet')
    return out.astype(np.complex64, copy=False)


def _init_worker(source_root, channel_code):
    global _WORKER_PACKETS, _WORKER_RECEIVERS
    sys.path.insert(0, str(channel_code))
    source = Path(source_root)
    contract = source_contract(source)
    _WORKER_PACKETS = native(source, 'L_s', contract['counts']['L_s'])
    with np.load(source / 'L_s_metadata.npz', allow_pickle=False) as metadata:
        base.validate_metadata('L_s', metadata)
        _WORKER_RECEIVERS = metadata['rx_i'].astype(np.int64)


def _augment(task):
    draw, index, slot = task
    namespace = f'w24_sat_aug_source_{AUG_SEED}_{draw}'
    return native_w24_satellite(_WORKER_PACKETS[index], PRACTICAL[slot],
                                SOURCE[int(_WORKER_RECEIVERS[index])], index, namespace)


def smoke(config):
    from .clean_aperture import ALL_CHIRPS, clean_iq

    base.smoke(config)
    source = Path(config['source_root'])
    contract = source_contract(source)
    count = contract['counts']['L_s']
    _init_worker(source, config['channel_code'])
    reference = np.load(config['reference_satellite'], mmap_mode='r', allow_pickle=False)
    if reference.shape != (2, count, 8, 2, 432) or reference.dtype != np.float32:
        raise ValueError('Historical W24 labeled-source augmentation has an unexpected shape')
    samples = []
    for draw, index in ((0, 0), (1, 1)):
        packet = _augment((draw, index, int(scene_slots(count, draw)[index])))
        aperture = clean_iq(packet[None], 384, ALL_CHIRPS, native_edges=True, edge_points=24)[0]
        if not np.allclose(aperture, reference[draw, index], rtol=2e-4, atol=2e-4):
            raise ValueError('Regenerated native satellite view differs from W24 source augmentation')
        samples.append(packet)
    checkpoint = base._load(Path(config['run_root']) / 'smoke_checkpoint.pt', 'cpu')
    model = base.AuthorRA().eval()
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    with torch.no_grad():
        logits = model(base.author_spectrogram(base._tensor_packets(np.stack(samples), slice(None), 'cpu')),
                       return_rx=False)
    if logits.shape != (2, 10) or not torch.isfinite(logits).all():
        raise ValueError('W24 augmented source smoke produced invalid logits')
    print('W24_SAT_SOURCE_MATCH_PASS samples=2 target_reads=0 U_truth_reads=0', flush=True)


def build_cache(config):
    source = Path(config['source_root'])
    root = Path(config['run_root'])
    contract = source_contract(source)
    count = contract['counts']['L_s']
    path = root / CACHE_NAME
    if path.exists():
        raise FileExistsError('Satellite cache already exists')
    output = np.lib.format.open_memmap(path, mode='w+', dtype=np.complex64, shape=(2, count, 8192))
    with ProcessPoolExecutor(max_workers=config['cpu_workers'], initializer=_init_worker,
                             initargs=(str(source), config['channel_code'])) as pool:
        for draw in (0, 1):
            slots = scene_slots(count, draw)
            tasks = ((draw, index, int(slot)) for index, slot in enumerate(slots))
            for index, packet in enumerate(pool.map(_augment, tasks, chunksize=12)):
                output[draw, index] = packet
                if (index + 1) % 500 == 0:
                    print('W24_SAT_CACHE', draw, index + 1, '/', count, flush=True)
    output.flush()
    base._write(root / 'satellite_source.json', dict(status='SOURCE_READY', role='L_s', count=count,
                draws=2, modes=list(PRACTICAL), seed=AUG_SEED, source_protocol=contract['protocol'],
                target_reads=0, U_truth_reads=0))


def train(config):
    root = Path(config['run_root'])
    meta = base._read(root / 'satellite_source.json')
    if (meta['status'] != 'SOURCE_READY' or meta['role'] != 'L_s' or meta['draws'] != 2
            or meta['seed'] != AUG_SEED or meta['target_reads'] or meta['U_truth_reads']):
        raise ValueError('The registered W24 source satellite cache is required')
    base.train(config, satellite_path=root / CACHE_NAME)


def predict(config):
    root = Path(config['run_root'])
    row = f"{config['variant']}-{config['seed']}"
    frozen = base._read(root / 'F' / row / 'complete.json')
    if frozen['training_satellite_batches'] != base.EPOCHS * base.STEPS:
        raise ValueError('Prediction requires the complete source satellite training schedule')
    return base.predict(config)


def _source_job(rt, kind):
    root = Path(rt['run_root'])
    config = dict(run_id=RUN, run_root=rt['run_root'], source_root=rt['source_root'],
                  channel_code=rt['channel_code'], reference_satellite=rt['reference_satellite'],
                  cpu_workers=rt['cpu_workers'], code_commit=rt['code_commit'])
    path = root / 'configs' / f'{kind}.json'
    base._write(path, config)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    log = root / 'logs' / f'{kind}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('x', encoding='utf-8') as stream:
        proc = subprocess.Popen([sys.executable, '-u', '-m', rt['runner'], kind, str(path)],
                                cwd=rt['release_root'], env=env, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT)
    print('W24_SAT_SOURCE_WORKER', kind, proc.pid, flush=True)
    return proc


def dispatch(rt):
    root = Path(rt['run_root'])
    if rt['run_id'] != RUN or root.name != RUN or root.parent.name != 'runs':
        raise ValueError('Unexpected immutable satellite run root')
    root.mkdir(parents=True, exist_ok=False)
    state = root / 'state.json'
    seeds, completed = [base.PILOT], []
    try:
        for kind, status in (('smoke', 'SOURCE_SMOKE'), ('cache', 'SOURCE_CACHE')):
            base._write(state, dict(status=status, completed=completed, seeds=seeds), update=True)
            if _source_job(rt, kind).wait():
                raise RuntimeError(f'W24 satellite source {kind} failed')
        index = 0
        while index < len(seeds):
            seed = seeds[index]
            row = f'pl-{seed}'
            gpu = base._wait_gpu(rt, state, f'train-{row}', completed, seeds)
            base._write(state, dict(status='SOURCE_TRAINING', row=row, completed=completed, seeds=seeds), update=True)
            if base._job(rt, 'train', seed, gpu, 'pl').wait():
                raise RuntimeError(f'Satellite source training failed for {row}')
            if seed == base.PILOT:
                validation = base._read(root / 'F' / row / 'complete.json')['validation']
                extra = base.next_seeds(validation['accuracy'])
                seeds.extend(extra)
                base._write(root / 'source_decision.json', dict(pilot=seed, validation=validation,
                            threshold=base.PILOT_SOURCE_ACCURACY, extra_seeds=list(extra), target_reads=0))
            base._predict_row(rt, state, completed, seeds, seed, 'pl')
            index += 1
        base._write(state, dict(status='PREDICTIONS_FROZEN', completed=completed, seeds=seeds,
                               target_truth_read=False), update=True)
    except Exception as error:
        base._write(state, dict(status='FAILED', error=str(error), completed=completed, seeds=seeds), update=True)
        raise


def main():
    base.RUN = RUN
    base.PL_THRESHOLD = PL_THRESHOLD
    base.VARIANTS = ('pl',)
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=('dispatch', 'smoke', 'cache', 'train', 'predict'))
    parser.add_argument('runtime', type=Path)
    args = parser.parse_args()
    {'dispatch': dispatch, 'smoke': smoke, 'cache': build_cache,
     'train': train, 'predict': predict}[args.kind](base._read(args.runtime))


if __name__ == '__main__':
    main()
