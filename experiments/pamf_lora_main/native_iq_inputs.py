"""Native-IQ representations for the fixed LoRa physical packets."""
import numpy as np
import torch
from scipy.signal import resample_poly

from .physical import rms_normalize


METHODS = ("riei", "drift", "ibrff", "sdg", "star_b")


def iq_tensor(packets, method, device):
    """Read full packets or the existing short cache as unit-RMS I/Q."""
    if method not in METHODS:
        raise ValueError(f"Unknown native LoRa method: {method}")
    packets = np.asarray(packets)
    if packets.ndim == 2 and packets.shape[1] == 8192 and np.iscomplexobj(packets):
        values = packets
        if method != "sdg":
            values = resample_poly(values[:, 2959:4209], 32, 125, axis=-1)[:, 32:288]
        iq = np.stack((values.real, values.imag), axis=1)
    elif method != "sdg" and packets.ndim == 3 and packets.shape[1:] == (2, 256):
        iq = packets
    else:
        raise ValueError("Expected native complex LoRa packets or 2x256 I/Q")
    iq = np.ascontiguousarray(iq, dtype=np.float32)
    if not np.isfinite(iq).all() or np.any(np.mean(np.sum(iq * iq, axis=1), axis=1) <= 0):
        raise ValueError("LoRa input must have finite nonzero energy")
    tensor = torch.frombuffer(iq, dtype=torch.float32).reshape(iq.shape).to(device)
    return rms_normalize(tensor)
