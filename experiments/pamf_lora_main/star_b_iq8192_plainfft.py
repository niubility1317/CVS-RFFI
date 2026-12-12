"""STAR B on a full LoRa packet and its ordinary, unpadded Fourier transform."""
from functools import partial

import torch

from experiments.star_pamf_practical import training as star
from . import native_iq_sdg_b32 as runner
from . import native_iq_star_warm as warm
from . import star_b_iq8192_fast as fast

RUN = "20261213-phase1-lora-star8192-plainfft-e200-pl095-s2026092702-r01"


def encode(x):
    if x.ndim != 3 or x.shape[1:] != (2, 8192):
        raise ValueError("STAR B requires one complete 2x8192 IQ packet")
    iq = torch.complex(x[:, 0], x[:, 1])
    spectrum = torch.fft.fft(iq, dim=-1, norm="ortho")
    return torch.cat((x, torch.stack((spectrum.real, spectrum.imag), dim=1)), dim=-1)


def configure():
    # Start from the original E200 recipe and StratifiedCycleSampler.
    fast.configure(pool=False)
    runner.RUN = RUN
    runner.smoke = warm.smoke
    star.encode_iq = encode
    star.encode_view = partial(fast.fast_view, recompute=False)
    original_config = runner.job_config

    def job_config(runtime, kind):
        cfg = original_config(runtime, kind)
        cfg.update(star_encoding_samples=16384, star_activation_checkpoint=False,
                   star_segmented_checkpoint=False, star_recompute_through=None,
                   star_iq_mode="raw", star_fft_mode="full_unpadded_8192",
                   star_paired_labeled=False, gpu_memory_fraction=.25)
        return cfg

    runner.job_config = job_config


if __name__ == "__main__":
    configure()
    runner.main()
