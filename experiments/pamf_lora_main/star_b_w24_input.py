"""STAR B on PAMF W24's exact eight-chirp source and target aperture."""
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from torch.nn import functional as F

from . import cis_comparison_train as common
from . import native_iq_full8192_star_b_pl095_lowmem as parent
from . import native_iq_models as models
from . import native_iq_sdg_b32 as runner
from . import native_iq_star_warm as warm
from . import native_iq_train as train
from . import ra_author_pl as base
from .clean_aperture import ALL_CHIRPS, clean_iq, native_edge_positions
from experiments.star_pamf_practical import training as star

RUN = '20261207-phase1-lora-star-b-w24-pl095-s2026092702-r01'
W24_SHAPE = (8, 2, 432)
FLAT_SAMPLES = 8 * 432
_ORIGINAL_SOURCE = common._source


def iq_tensor(packets, method, device):
    if method != 'star_b':
        raise ValueError('The W24 adapter is restricted to STAR B')
    packets = np.asarray(packets)
    if packets.ndim == 2 and packets.shape[1] == 8192 and np.iscomplexobj(packets):
        iq = clean_iq(packets, 384, ALL_CHIRPS, native_edges=True, edge_points=24)
    elif packets.ndim == 4 and tuple(packets.shape[1:]) == W24_SHAPE and packets.dtype == np.float32:
        iq = packets
    else:
        raise ValueError('Expected native complex packets or the complete W24 aperture')
    if not np.isfinite(iq).all():
        raise ValueError('W24 IQ must be finite')
    # STAR receives every W24 value in the existing chirp/within-chirp order.
    # W24 has already normalized the complete packet using its 384-point cores.
    flat = np.ascontiguousarray(iq.transpose(0, 2, 1, 3).reshape(len(iq), 2, FLAT_SAMPLES))
    return torch.frombuffer(flat, dtype=torch.float32).reshape(flat.shape).to(device)


def input_for(method, iq):
    if method != 'star_b' or iq.ndim != 3 or tuple(iq.shape[1:]) != (2, FLAT_SAMPLES):
        raise ValueError('STAR B expects its complete, flattened W24 input')
    return iq


def star_encode_iq(x):
    if x.ndim != 3 or tuple(x.shape[1:]) != (2, FLAT_SAMPLES):
        raise ValueError('STAR B W24 encoding expects [B, 2, 3456]')
    iq = torch.complex(x[:, 0], x[:, 1])
    padded = F.pad(iq, (0, FLAT_SAMPLES))
    spectrum = torch.fft.fft(padded, dim=-1, norm='ortho')
    missing = torch.zeros_like(padded)
    encoded = torch.cat((padded, missing, spectrum, missing), dim=-1)
    return torch.stack((encoded.real, encoded.imag), dim=1)


def w24_source(config):
    # Original source reader enforces the source/target and U-label boundaries.
    data, _ = _ORIGINAL_SOURCE(config)
    folder = Path(config['w24_source_cache'])
    manifest = base._read(folder / 'complete.json')
    if (manifest['status'] != 'CLEAN_SOURCE_READY' or manifest['samples'] != 384
            or manifest['source_protocol'] != 'lora_full_packets_v1'
            or manifest['chirps'] != list(ALL_CHIRPS)
            or manifest['native_edge_positions'] != list(native_edge_positions(24))):
        raise ValueError('Expected the original PAMF W24 source aperture')
    for role, (raw, labels, receivers) in data.items():
        if role == 'U_s' and labels is not None:
            raise ValueError('U_s transmitter labels must remain hidden')
        values = np.load(folder / f'{role}.npy', mmap_mode='r', allow_pickle=False)
        if values.shape != (len(raw), *W24_SHAPE) or values.dtype != np.float32:
            raise ValueError(f'Unexpected W24 {role} cache')
        data[role] = values, labels, receivers
    sat_root = Path(config['w24_l_satellite_root'])
    sat_meta = base._read(sat_root / 'satellite_source.json')
    if (sat_meta['status'] != 'SOURCE_READY' or sat_meta['role'] != 'L_s'
            or sat_meta['count'] != len(data['L_s'][0]) or sat_meta['draws'] != 2
            or sat_meta['seed'] != 2026112548 or sat_meta['target_reads']):
        raise ValueError('Expected the original W24 labeled-source satellite cache')
    satellite = np.load(sat_root / 'L_s_satellite.npy', mmap_mode='r', allow_pickle=False)
    if satellite.shape != (2, len(data['L_s'][0]), *W24_SHAPE) or satellite.dtype != np.float32:
        raise ValueError('Unexpected W24 labeled-source satellite aperture')
    return data, satellite


def job_config(runtime, kind):
    config = warm.job_config(runtime, kind)
    project = PurePosixPath(runtime['project'])
    config.update(
        gpu_memory_fraction=.45, star_pseudo_threshold=.95,
        input_samples=FLAT_SAMPLES, star_encoding_samples=8 * FLAT_SAMPLES,
        star_activation_checkpoint=True, star_segmented_checkpoint=True,
        star_saved_tensor_cpu_offload=True, w24_input_shape=list(W24_SHAPE),
        w24_source_cache=str(project / 'runs/20261125-phase1-lora-pamf-tri-clean-nativewide98-m2-r01/clean_cache/384-all8-nativeedges24'),
        w24_l_satellite_root=str(project / 'runs/20261125-phase1-lora-pamf-w24-sat-aug-s2026092702-r01'),
    )
    return config


def configure():
    parent.configure()
    runner.RUN = RUN
    runner.job_config = job_config
    train.iq_tensor = iq_tensor
    models.input_for = input_for
    star.encode_iq = star_encode_iq
    common._source = w24_source


if __name__ == '__main__':
    configure()
    runner.main()
