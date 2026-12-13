"""Packet-local, non-neural W24 input transforms for one 256-point PAMF call."""
import numpy as np

from .clean_aperture import ALL_CHIRPS, clean_iq
from .data import BANDWIDTH_HZ, WINDOW_START

MODES = ('coherent', 'onset', 'phase', 'spectrum', 'joint', 'relative')
# W24 centers are acquired on the 384 kHz grid. The native edges stay at 1 MHz.
TIME = np.r_[WINDOW_START + np.arange(384)*1000/384, :24, 1000:1024] * 1e-6


def chirp(t):
    return np.exp(2j*np.pi*BANDWIDTH_HZ*(t*t/(2*.001024)-t/2)).astype(np.complex64)


INVERSE = chirp(TIME).conj()
REFERENCE = chirp(WINDOW_START*1e-6 + np.arange(256)/256000)


def aperture(packets):
    return clean_iq(packets, 384, ALL_CHIRPS, native_edges=True, edge_points=24)


def unit(z):
    return z / np.maximum(abs(z), 1e-7)


def blocks(z, n):
    return z.reshape(len(z), n, -1).mean(-1)


def encode(batch, mode):
    """All operations before calibration act on one packet at a time."""
    if batch.ndim != 4 or batch.shape[1:] != (8, 2, 432) or mode not in MODES:
        raise ValueError('Expected a registered W24 mode and eight complete 384+24+24 chirps')
    z = batch[:, :, 0] + 1j*batch[:, :, 1]
    a = z * INVERSE
    center = a[:, :, :384]
    # Refine the integer dechirped peak using a 36-sample phase increment.
    k = np.argmax(abs(np.fft.fft(center, axis=-1)), axis=-1)
    k = ((k+192) % 384-192)*1000
    delta = (center[:, :, 36:]*center[:, :, :-36].conj()).mean(-1)
    lag = 36/384000
    hz = k + np.angle(delta*np.exp(-2j*np.pi*k*lag))/(2*np.pi*lag)
    aligned = a*np.exp(-2j*np.pi*hz[:, :, None]*TIME)
    gain = aligned[:, :, :384].mean(-1)
    if not np.isfinite(gain).all() or (abs(gain) < 1e-7).any():
        raise ValueError('Empty or nonfinite LoRa chirp')
    aligned /= gain[:, :, None]
    ref = aligned[:, 1:7].mean(1)
    start = aligned[:, 0] - ref
    steady = aligned[:, 1:].mean(1) - 1

    if mode == 'coherent':
        # A time-ordered coherent waveform, including both native edges.
        m = aligned.mean(1)-1
        grid = np.linspace(0, 384, 209, dtype=int)
        middle = np.add.reduceat(m[:, :384], grid[:-1], axis=1)/np.diff(grid)
        parts = (m[:, 384:408], middle, m[:, 408:])
    else:
        # 24 native leading samples + 48 early center samples + 24 trailing samples.
        transient = np.concatenate((start[:, 384:408], start[:, :48], start[:, 408:]), axis=1)
        edges = steady[:, 384:]
        body = blocks(steady[:, :384], 96)
        if mode == 'onset':
            parts = (transient, blocks(start[:, :384], 16), edges, body)
        else:
            # Cancel a packet-wide phase increment. No absolute carrier offset or RX ID.
            cross = center[:, 1:] * center[:, :-1].conj()
            increments = unit(cross.mean(-1))
            drift = increments * unit(increments[:, 2:].mean(1, keepdims=True)).conj()
            local = unit(cross.reshape(len(z), 7, 16, 24).mean(-1))
            residual = np.angle(local*increments[:, :, None].conj())
            # I = local slope within a chirp pair. Q = relative phase progression.
            phase = residual[:, :, :8] + 1j*residual[:, :, 8:]
            change = start[:, 48:96].mean(1) - start[:, 96:144].mean(1)
            angles = np.angle(drift) + 1j*np.angle(unit(gain[:, 1:]*gain[:, :-1].conj())*increments.conj())
            track = np.concatenate((phase.reshape(len(z), 56), angles, change[:, None]), axis=1)
            if mode == 'phase':
                parts = (transient, edges, track, blocks(steady[:, :384], 48))
            elif mode == 'relative':
                # Estimate the first-to-steady transient without fitting a separate
                # tone to the first chirp. Keep the early relative phase slope.
                stable = z[:, 1:7]
                align = (stable[:, :, 40:344].conj()*z[:, :1, 40:344]).mean(-1)
                align /= (abs(stable[:, :, 40:344])**2).mean(-1).clip(1e-8)
                template = (stable*align[:, :, None]).mean(1)
                relative = (z[:, 0]-template)*template.conj()/(abs(template)**2+.01)
                parts = (relative[:, 384:408], relative[:, :72], blocks(relative[:, :384], 48),
                         edges, track)
            else:
                f = np.fft.fft(aligned[:, 1:, :384], axis=-1)/384
                # Paired positive/negative bands of the coherent and incoherent spectrum.
                def bands(power, n):
                    return blocks(np.log(np.maximum(power[:, 1:193], 1e-9)), n) + 1j*blocks(
                        np.log(np.maximum(power[:, -1:-193:-1], 1e-9)), n)
                # Include Nyquist once in each half and keep the same shape on both sides.
                if mode == 'spectrum':
                    parts = (transient, edges, bands(abs(f.mean(1)), 64),
                             bands(np.mean(abs(f), axis=1), 48))
                else:
                    parts = (transient, edges, track, bands(abs(f.mean(1)), 48))
    packed = np.concatenate(parts, axis=1)
    if packed.shape[1] != 256 or not np.isfinite(packed).all():
        raise ValueError('W24 preprocessing did not produce a finite 256-point packet')
    return np.stack([packed.real, packed.imag], axis=1).astype(np.float32)


def calibration(labeled):
    """Robust per-coordinate location and scale from training L IQ alone."""
    median = np.median(labeled, axis=0)
    scale = np.maximum(1.4826*np.median(abs(labeled-median), axis=0), 1e-5)
    return median, scale


def normalize(data, stats):
    median, scale = stats
    signal = np.arcsinh((data-median)/scale)
    iq = (signal[:, 0]+1j*signal[:, 1])*REFERENCE
    rms = np.sqrt(np.mean(abs(iq)**2, axis=1, keepdims=True))
    if not np.isfinite(rms).all() or (rms < 1e-7).any():
        raise ValueError('Empty calibrated W24 packet')
    iq = iq/rms
    return np.stack((iq.real,iq.imag),axis=1)[:, None].astype(np.float32)
