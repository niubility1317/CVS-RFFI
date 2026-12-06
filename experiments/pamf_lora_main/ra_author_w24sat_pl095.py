"""LoRa author/W24-source-augmentation single-seed run with PL 0.95."""
from pathlib import Path

import numpy as np
import torch

from . import ra_author_pl as base
from . import ra_author_w24sat as parent

RUN = '20261206-phase1-lora-author-w24sat-pl095-s2026092702-r02'
SHARED_RUN = '20261204-phase1-lora-author-w24sat-pl-m3-r01'


def reuse_source_cache(config):
    root = Path(config['run_root'])
    source = root.parent / SHARED_RUN
    metadata = base._read(source / 'satellite_source.json')
    if (metadata['status'] != 'SOURCE_READY' or metadata['role'] != 'L_s'
            or metadata['draws'] != 2 or metadata['seed'] != parent.AUG_SEED
            or metadata['target_reads'] or metadata['U_truth_reads']):
        raise ValueError('Expected the registered W24 source-L satellite cache')
    cache = source / parent.CACHE_NAME
    if not cache.is_file():
        raise FileNotFoundError('Registered source-L satellite cache is missing')
    (root / parent.CACHE_NAME).symlink_to(cache)
    base._write(root / 'satellite_source.json', dict(metadata, reused_from=str(source)))
    print('W24_SAT_SOURCE_REUSED', source, flush=True)


def smoke_reused(config):
    base.smoke(config)
    source = Path(config['run_root']).parent / SHARED_RUN
    metadata = base._read(source / 'satellite_source.json')
    cache = base.load_satellite_cache(source / parent.CACHE_NAME, metadata['count'])
    checkpoint = base._load(Path(config['run_root']) / 'smoke_checkpoint.pt', 'cpu')
    model = base.AuthorRA().eval()
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    samples = np.stack((cache[0, 0], cache[1, 1]))
    with torch.no_grad():
        logits = model(base.author_spectrogram(base._tensor_packets(samples, slice(None), 'cpu')),
                       return_rx=False)
    if logits.shape != (2, 10) or not torch.isfinite(logits).all():
        raise ValueError('Cached source satellite smoke produced invalid logits')
    print('W24_SAT_SOURCE_CACHE_SMOKE_PASS target_reads=0 U_truth_reads=0', flush=True)


def configure():
    parent.RUN = RUN
    parent.PL_THRESHOLD = .95
    parent.build_cache = reuse_source_cache
    parent.smoke = smoke_reused
    base.next_seeds = lambda accuracy: ()
    base.RUN = RUN
    base.PL_THRESHOLD = .95
    base.VARIANTS = ('pl',)


if __name__ == '__main__':
    configure()
    parent.main()
