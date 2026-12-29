"""Measurement model for field observability. No capture reader or learned model."""
from pathlib import Path
import csv
import sys
import numpy as np
from scipy.signal import resample_poly
from scipy.stats import rankdata
from verify_geometry import reference, nonlinear, profile

SEED = 20261229
REPEATS = 16
N, K, Q = 36, 5, 8
AXES = ("null", "linear", "mirror", "cubic", "fifth_residual", "memory", "blend")
DOMAINS = ("same_rx", "other_rx", "other_rx_drive80")
T, KEEP, SHORT, LONG = reference()
USED = T != 0
F = T[USED] % 64
SHARED = T[KEEP]


def delay(x, n):
    return np.pad(x[..., :-n], [(0, 0)] * (x.ndim - 1) + [(n, 0)])


def preamble():
    # 100 Msps. One long period spans 320 samples. Include its 160-sample GI.
    def symbol(coeff):
        a = np.zeros(320, complex)
        a[T % 320] = coeff
        return np.fft.ifft(a) * 320
    s, l = symbol(SHORT), symbol(LONG)
    return np.r_[np.tile(s[:80], 10), l[-160:], l, l]


def fifth_projection():
    def contrast(order):
        s, l = (nonlinear(x, order)[KEEP] for x in (SHORT, LONG))
        return profile(s / SHORT[KEEP] - l / LONG[KEEP])
    d3, d5 = contrast(3), contrast(5)
    return np.vdot(d3, d5) / np.vdot(d3, d3)


def basis(x):
    b3 = x * abs(x)**2
    rest = b3 * abs(x)**2 - fifth_projection() * b3
    return np.stack([delay(x, 4), x.conj(), b3, rest, delay(b3, 4)])


def rms(x):
    return np.sqrt(np.mean(abs(x)**2, axis=-1, keepdims=True))


def cn(rng, shape):
    return (rng.standard_normal(shape) + 1j*rng.standard_normal(shape)) / np.sqrt(2)


def radios(rng):
    # Shared parent per pair. A/B perturbations are symmetric around this base.
    base = cn(rng, (N//2, 5))*[.025, .025, .009, 0, .004]
    base[:, 2] -= .018
    phi = np.exp(2j*np.pi*rng.random((N//2, 5)))
    banks = {}
    for axis in AXES:
        mask = np.array([a == axis or axis == "blend" for a in AXES[1:-1]])
        d = phi*mask / rms(BASIS).T
        if axis != "null":
            d *= .02*rms(X) / rms(d @ BASIS)
            np.testing.assert_allclose(rms(d @ BASIS) / rms(X), .02)
        banks[axis] = np.r_[base + d, base - d]
    return banks


def rx(rng):
    return .018 * cn(rng, ()), -.004 + .002 * cn(rng, ()), rng.normal()*6500


def environment(rng, count, receiver):
    # Independent packet/channel draws. Common random numbers across mechanisms.
    m = (count, 1)
    phase = np.exp(2j*np.pi*rng.random(m))
    h = np.c_[phase, .25*cn(rng, m), .13*cn(rng, m)]
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    freq = receiver[2] + rng.normal(0, 1200, m)
    noise = cn(rng, (count, X.size)) * np.sqrt(5) * 10**(-rng.uniform(25, 35, m)/20)
    return receiver, h, freq, noise


def rotate(a, freq, sample_rate):
    return a * np.exp((2j*np.pi/sample_rate) * freq * np.arange(a.shape[-1]))


def channel(a, env):
    (im, amp, _), h, freq, noise = env
    v = a*h[:, :1] + delay(a, 5)*h[:, 1:2] + delay(a, 15)*h[:, 2:3]
    v = rotate(v, freq, 1e8)
    v = v + im*v.conj() + amp*v*abs(v)**2 + noise
    return resample_poly(resample_poly(v, 1, 4, axis=1), 4, 5, axis=1)


def offset(a, lag):
    return np.angle((a[:, lag:] * a[:, :-lag].conj()).sum(1, keepdims=True))/(2*np.pi*lag)


def equalize(y):
    # Known start. Approximate CFO, LTF estimate, MMSE and frequency reinsertion.
    coarse = offset(y[:, 16:160], 16)
    v = rotate(y, -coarse, 1)
    fine = offset(v[:, 192:320], 64)
    v = rotate(v, -fine, 1)
    fft = np.fft.fft(v.reshape(-1, 5, 64), axis=2) / 64
    active = fft[:, :, F]
    h = active[:, 3:5].mean(1) / LONG[USED]
    nv = np.mean(abs(active[:, 3]-active[:, 4])**2, axis=1, keepdims=True) * 52/2
    weight = h.conj() / np.maximum(abs(h)**2 + nv, 1e-12)
    out = np.zeros_like(fft)
    out[:, :, F] = active * weight[:, None]
    z = np.fft.ifft(out, axis=2).reshape(-1, 320) * 64
    out = resample_poly(rotate(z, coarse+fine, 1), 5, 4, axis=1)[:, :256]
    return out/rms(out)


def features(z):
    # Only the returned 256 samples are accessible to this estimator.
    a = z[:, 40:160]
    a = rotate(a, -offset(a, 20), 1)
    field = np.fft.fft(a.reshape(-1, 6, 20).mean(1), axis=1)[:, (SHARED//4) % 20]/20
    ratio = field / SHORT[KEEP]
    # Dimensionless, invariant to common complex gain.
    return ratio / ratio.mean(1, keepdims=True) - 1


X = preamble()
BASIS = basis(X)


def measure(bank, drive, env, count):
    x = X*drive
    front = x + bank @ basis(x)
    return features(equalize(channel(front.repeat(count, axis=0), env))).reshape(N, count, -1)


def d2(a, b):
    return np.sum(abs(a[..., None, :] - b)**2, axis=-1)


def predict(s, q, n):
    # Larger is more plausible. Calibrate from the known bank alone.
    s = s[:n]
    c = s.mean(1)
    own = np.sum(abs(s - (K*c[:, None]-s)/(K-1))**2, axis=-1)
    other = d2(s, c)
    other[np.arange(n), :, np.arange(n)] = np.inf
    cutoff = .5 * (np.median(own) + np.median(other.min(2)))
    dist = d2(q, c)
    return cutoff - dist.min(2), dist.argmin(2)


def rank_auc(pos, neg):
    p, m = pos.size, neg.size
    return (rankdata(np.r_[pos.ravel(), neg.ravel()])[:p].sum() - p*(p+1)/2) / (p*m)


def score(s, q):
    # Synthetic balanced pairs only. Geometry and scores are fixed before scoring.
    pred = {n: predict(s, q, n) for n in (6, 11, 16, 26)}
    sister = (np.arange(N)+N//2) % N
    centers = s.mean(1)
    d = d2(q, centers)
    base = np.arange(N)
    self_scores = -d[base, :, base]
    sister_scores = -d[sister, :, base]
    twin_auc = np.mean([rank_auc(a, b) for a, b in zip(self_scores, sister_scores)])
    delta = centers - centers[sister]
    test = q.mean(1)
    direction = test - test[sister]
    cos = np.mean(np.real((delta.conj()*direction).sum(1)) /
                  (np.linalg.norm(delta, axis=1)*np.linalg.norm(direction, axis=1)))
    for n, (a, p) in pred.items():
        right = p[:n] == np.arange(n)[:, None]
        accept = a[:n] >= 0
        A, R = np.mean(right & accept), np.mean(a[n:] < 0)
        yield dict(n=n, twin_auc=twin_auc, orientation=cos, auc=rank_auc(a[:n], a[n:]),
                   B=right.mean(), C=accept.mean(), A=A, R=R, loss=right.mean()-A,
                   H=2*A*R/(A+R) if A+R else 0.)


def trial(seed):
    rng = np.random.default_rng(seed)
    banks = radios(rng)
    a, b = rx(rng), rx(rng)
    se = environment(rng, N*K, a)
    packet_seed = rng.integers(2**32)
    same, other = [environment(np.random.default_rng(packet_seed), N*Q, v) for v in (a,b)]
    for key, bank in banks.items():
        s = measure(bank, 1., se, K)
        for name, env, drive in zip(DOMAINS, [same, other, other], [1., 1., .8]):
            q = measure(bank, drive, env, Q)
            for row in score(s, q):
                yield dict(seed=seed, axis=key, domain=name, **row)


def check():
    assert X.size == 1600 and np.count_nonzero(KEEP) == 12
    np.testing.assert_allclose(X[:800].reshape(10, 80), np.tile(X[:80], (10, 1)), atol=1e-12)
    np.testing.assert_allclose(X[960:1280], X[1280:])
    ideal = X[None, ::5]
    z = equalize(ideal)
    assert z.shape == (1, 256) and np.max(abs(features(z))) < .005
    np.testing.assert_allclose(features(z), features(2j*z), atol=1e-12)
    banks = radios(np.random.default_rng(SEED))
    np.testing.assert_array_equal(*np.split(banks["null"], 2))
    assert rank_auc(np.ones(8), np.ones(8)) == .5
    assert rank_auc(np.ones(8), np.zeros(8)) == 1.
    # Excluded identities have no access to the support bank.
    rng = np.random.default_rng(3)
    s, q = cn(rng, (N,K,12)), cn(rng, (N,Q,12))
    before = predict(s, q, 6)
    s[6:] *= 1e6
    for a, b in zip(before, predict(s, q, 6)):
        np.testing.assert_array_equal(a, b)
    print("PASS ideal fields, scalar, twins, ties, bank isolation", flush=True)


if __name__ == "__main__":
    check()
    if sys.argv[1:] != ["--check"]:
        dest = Path(sys.argv[1])
        with dest.open("x", encoding="utf8", newline="") as fp:
            for i in range(REPEATS):
                batch = list(trial(SEED+i))
                if i == 0:
                    writer = csv.DictWriter(fp, list(batch[0]))
                    writer.writeheader()
                assert len(batch) == 84
                writer.writerows(batch)
                fp.flush()
                print("replicate", i+1, "rows", len(batch), flush=True)
