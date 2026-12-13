"""LoRa full-packet STAR B: compact IQ plus per-chirp relative Fourier response."""
from dataclasses import replace
from functools import partial

import numpy as np
import torch

from experiments.star_pamf_practical import training as star
from . import native_iq_sdg_b32 as runner
from . import native_iq_star_warm as warm
from . import star_b_iq8192_fast as fast

RAW = "20261213-phase1-lora-star8192-compact-e200-pl095-s2026092702-r01"
ALIGNED = "20261213-phase1-lora-star8192-aligned-e200-pl095-s2026092702-r01"
WIDTH = 8192 + 8 * 128


def _normalize(z):
    return z * z.square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-10).rsqrt()


def encode(x, *, aligned, taper_time=False):
    """All statistics are local to one preamble. Both slots use all eight chirps."""
    if x.ndim != 3 or x.shape[1:] != (2, 8192):
        raise ValueError("Expected complete 2x8192 LoRa IQ")
    iq = torch.complex(x[:, 0], x[:, 1]).reshape(-1, 8, 1024)
    # Repeated preamble symbols are 1024 native samples apart. Remove the
    # mean phase increment before comparing corresponding Fourier bins.
    step = (iq[:, 1:] * iq[:, :-1].conj()).sum((1, 2), keepdim=True).angle()
    index = torch.arange(8, device=x.device).reshape(1, 8, 1)
    phase = -step * index
    corrected = iq * torch.complex(phase.cos(), phase.sin())
    spectrum = torch.fft.fft(corrected, dim=-1, norm="ortho")
    # 125 kHz / (1 MHz / 1024) = 128 occupied bins, in signed order.
    band = torch.cat((spectrum[..., -64:], spectrum[..., :64]), -1)
    ref = band.mean(1, keepdim=True)
    relative = (band - ref) * ref.conj() / (ref.abs().square() + .18)
    relative = torch.complex(_normalize(relative.real), _normalize(relative.imag))
    if aligned:
        if taper_time:
            # Leave the relative spectrum untouched. Remove out-of-band noise
            # from the time view before estimating its shared phase.
            k = torch.arange(1024, device=x.device)
            distance = torch.minimum(k, 1024 - k)
            ramp = ((distance - 80) / 16).clamp(0, 1)
            weight = 0.5 * (1 + torch.cos(torch.pi * ramp))
            corrected = torch.fft.ifft(spectrum * weight, dim=-1, norm="ortho")
        common = corrected.mean(1, keepdim=True)
        iq = corrected * (common.conj() / common.abs().clamp_min(1e-6))
    features = torch.cat((iq.flatten(1), relative.flatten(1)), -1)
    return torch.stack((features.real, features.imag), 1)


class PairedSampler:
    """Use all 56 packets per TX/RX once, with a cross-RX positive for each anchor."""
    def __init__(self, labels, rx, seed):
        self.seed = seed
        self.groups = [[np.flatnonzero((labels == y) & (rx == r)) for r in range(5)]
                       for y in range(10)]
        if len(labels) != 2800 or any(len(g) != 56 for row in self.groups for g in row):
            raise ValueError("Unexpected LoRa source-L strata for paired sampling")

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        pairs = []
        for groups in self.groups:
            pools = np.stack([rng.permutation(g) for g in groups])
            # Pair each receiver with the next one in a random cycle. The
            # even and odd columns partition the samples without replacement.
            order = rng.permutation(5)
            pairs.append(np.stack((pools[order, ::2], pools[np.roll(order, 1), 1::2]),
                                  axis=-1).reshape(-1, 2)[rng.permutation(140)])
        labels = np.tile(rng.permutation(10), 140).reshape(175, 8)
        offsets = np.arange(140).repeat(10).reshape(175, 8)
        rows = np.stack(pairs)[labels, offsets]
        # Mix packet order inside each balanced L16 batch.
        return iter(rng.permuted(rows.reshape(175, 16), axis=1).reshape(-1).tolist())


def configure(aligned=False):
    fast.configure(pool=False)
    runner.RUN = ALIGNED if aligned else RAW
    runner.smoke = warm.smoke
    star.encode_iq = partial(encode, aligned=aligned)
    star.encode_view = partial(fast.fast_view, recompute=False)
    star.RECIPE = replace(star.RECIPE, lr_model=.0005)
    warm.common._star_sampler = PairedSampler
    original_config = runner.job_config

    def job_config(runtime, kind):
        cfg = original_config(runtime, kind)
        cfg.update(star_encoding_samples=WIDTH, star_activation_checkpoint=False,
                   star_segmented_checkpoint=False, star_recompute_through=None,
                   star_iq_mode="phase_aligned" if aligned else "raw",
                   star_fft_mode="per_chirp_relative_128", star_paired_labeled=True,
                   gpu_memory_fraction=.25)
        return cfg

    runner.job_config = job_config


if __name__ == "__main__":
    configure()
    runner.main()
