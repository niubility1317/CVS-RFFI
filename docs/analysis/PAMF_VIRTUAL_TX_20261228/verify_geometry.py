"""Deterministic check of the paper note using public 802.11a coefficients only.

No captured samples, generated packets, trained models, random draws, or fitting.
We use Fourier coefficients on the integer frequency axis. In particular, the
nonlinear terms use linear convolution, not circular convolution on 64 bins.
See README.md for assumptions and exclusions. Run with Python 3 and NumPy.
"""
import json

import numpy as np


def reference():
    # IEEE Std 802.11a-1999, 17.3.3, eqs. (6) and (8), bins -26,...,26.
    k = np.arange(-26, 27)
    active = (k != 0) & (k % 4 == 0)
    short = np.zeros(k.size, dtype=complex)
    signs = np.array([1, -1, 1, -1, -1, 1, -1, -1, 1, 1, 1, 1])
    short[active] = signs * (1 + 1j) * np.sqrt(13 / 6)
    long = np.array([
        1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1,
        0,
        1, -1, -1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, 1, 1,
    ], dtype=complex)
    np.testing.assert_allclose([np.vdot(x, x) for x in (short, long)], [52, 52])
    assert np.count_nonzero(long) == 52 and long[26] == 0
    return k, active, short / np.sqrt(52), long / np.sqrt(52)


def nonlinear(coeff, order):
    # Fourier coefficients of x |x|^(order-1) for a periodic analytic reference.
    power = np.convolve(coeff, coeff[::-1].conj())
    out = coeff
    for _ in range((order - 1) // 2):
        out = np.convolve(out, power)
    lo = (out.size - coeff.size) // 2
    return out[lo:lo + coeff.size]


def profile(x):
    return x - x.mean()


def normalized(x):
    return x / np.linalg.norm(x, axis=0)


def coherence(x, y):
    return float(abs(np.vdot(normalized(x), normalized(y))))


def angular_check():
    k, keep, short, long = reference()

    def contrast(s, l):
        return s[keep] / short[keep] - l[keep] / long[keep]

    mirror = contrast(short[::-1].conj(), long[::-1].conj())
    np.testing.assert_allclose(abs(mirror), np.sqrt(2))
    # Any shared diagonal response cancels in the ideal high-SNR ratio.
    lin = np.exp(-2j * np.pi * k * 3 / 80)
    np.testing.assert_allclose(contrast(lin * short, lin * long), 0, atol=1e-13)
    diff = {p: contrast(nonlinear(short, p), nonlinear(long, p)) for p in (3, 5)}
    # Cross-check the two polynomial columns by Fourier quadrature. Degrees
    # through 5 contain at most +/-130 harmonics before the final projection.
    harmonics = np.exp(2j * np.pi * np.outer(np.arange(512) / 512, k))
    for coeff in (short, long):
        signal = harmonics @ coeff
        for order in (3, 5):
            recovered = harmonics.conj().T @ (signal * abs(signal)**(order - 1)) / 512
            np.testing.assert_allclose(recovered, nonlinear(coeff, order), atol=1e-12)
    d3, d5 = profile(diff[3]), profile(diff[5])
    corr = coherence(d3, d5)
    projection = d3 * (np.vdot(d3, d5) / np.vdot(d3, d3))
    unexplained = np.linalg.norm(d5 - projection)**2 / np.linalg.norm(d5)**2
    np.testing.assert_allclose(unexplained, 1 - corr**2, atol=1e-13)

    # Independent algebraic check of first-order quotient and its sign.
    for s, l in [(short[::-1].conj(), long[::-1].conj())] + [
        (nonlinear(short, p), nonlinear(long, p)) for p in (3, 5)
    ]:
        def ratio(a):
            return (1 + a * s[keep] / short[keep]) / (1 + a * l[keep] / long[keep])
        eps = 1e-6
        derivative = (ratio(eps) - ratio(-eps)) / (2 * eps)
        np.testing.assert_allclose(derivative, contrast(s, l), rtol=1e-8, atol=1e-9)

    # m is a 25-MHz time step. Each tap delays the entire nonlinear basis.
    # First remove one complex common response, then normalize each column.
    bases = []
    for taps in (1, 2, 3, 4):
        delay = np.exp(-2j * np.pi * k[keep, None] * np.arange(taps)[None, :] / 80)
        parts = []
        for raw in (diff[3], diff[5]):
            a = delay * raw[:, None]
            parts.append(normalized(a - a.mean(axis=0)))
        combined = np.column_stack(parts)
        singular = np.linalg.svd(combined, compute_uv=False)
        bases.append({
            "taps_per_order": taps,
            "complex_columns": combined.shape[1],
            "complex_rank_rtol_1e-10": int(np.sum(singular > 1e-10 * singular[0])),
            "sigma_max_over_min": float(singular[0] / singular[-1]),
            "singular_values": singular.tolist(),
        })

    return {
        "scope": "analytic steady fields, common-tone ratios, noiseless ideal equalization; no WiSig data",
        "shared_tones": k[keep].tolist(),
        "mirror_contrast_abs_per_tone": abs(mirror).tolist(),
        "mirror_contrast_after_centering_rms": float(np.sqrt(np.mean(abs(profile(mirror))**2))),
        "unprojected_cubic_quintic_abs_cosine": coherence(diff[3], diff[5]),
        "projected_cubic_quintic_abs_cosine": corr,
        "quintic_energy_fraction_outside_cubic": float(unexplained),
        "projected_mirror_cubic_abs_cosine": coherence(profile(mirror), d3),
        "projected_mirror_quintic_abs_cosine": coherence(profile(mirror), d5),
        "centered_delay_bases": bases,
    }


if __name__ == "__main__":
    print(json.dumps(angular_check(), ensure_ascii=False, indent=2))
