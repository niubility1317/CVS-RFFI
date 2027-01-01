"""pOwn54 and the original native brepel episode, with separate fixed L_s calibration."""
import numpy as np
import torch

from . import boundary
from .source import require

SEED = 2027010108
# Fraction of new radio profiles, coefficient on the full native brepel task.
PLANS = {
  "toneB100_e75": [0, 1],
  "stableB100_e75": [1, 1],
  "blendB100_e75": [0.5, 1],
  "toneB50_e75": [0, 0.5],
  "stableB50_e75": [1, 0.5],
  "blendB50_e75": [0.5, 0.5],
  "stableB0_e75": [1, 0],
  "blendB0_e75": [0.5, 0]
}
COLUMNS = ['b_genuine','b_rival','b_unique','b_pull','b_repel','b_tau','b_weighted']


def assignment(portion):
    require(portion in (0, .5, 1), 'Expected a whole or balanced half bank')
    rng = np.random.default_rng(SEED + 2)
    selected = np.zeros((288, 6), dtype=bool)
    for j in range(6):
        selected[rng.permutation(288)[:int(288 * portion)], j] = True
    return selected.ravel()


def stable_profiles(obs, original, portion, ids):
    """Denoise the TX offsets, never the per-packet residual used by the simulator."""
    require(obs.shape == (15, 6, 70, 256) and original.shape == (15, 1728, 256)
            and obs.is_complex() and ids.shape == (5550, 432) and portion in (.5, 1),
            'Need all fifteen labeled domains, original profiles and the frozen query draw')
    from .radio_realism import coeff
    def put(a):
        return torch.utils.dlpack.from_dlpack(np.ascontiguousarray(a)).to(obs.device)
    cell = obs.mean(2)
    common = cell.mean(1, keepdim=True)
    tx = cell - common
    # Half-difference has the variance of the full 70-packet average under iid noise.
    half = .5 * (obs[:, :, ::2].mean(2) - obs[:, :, 1::2].mean(2))
    half = half - half.mean(1, keepdim=True)
    noise = half.abs().square().mean((1, 2), keepdim=True)
    anchor = common.mean(0, keepdim=True)
    gain = (common * anchor.conj()).sum(2, keepdim=True) / anchor.abs().square().sum()
    require(bool(torch.isfinite(gain).all() & (gain.abs() > 1.e-5).all()),
            'Unobservable common response')
    # No averaging across the five receivers until their complex gains are aligned.
    aligned = (tx / gain).reshape(5, 3, 6, 256).mean(1)
    other = (aligned.sum(0, keepdim=True) - aligned) / 4
    prior = gain * other.repeat_interleave(3, dim=0)
    power = (tx - prior).abs().square().mean((1, 2), keepdim=True)
    shrink = (noise / power.clamp_min(1.e-12)).clamp(0, 1)
    clean = tx + shrink * (prior - tx)
    # Each identity carries one contrast and one rotation across all RX, days and roles.
    angles = np.random.default_rng(SEED + 1).uniform(0., 2*np.pi, (1728, 1))
    c = coeff(6, 1728, SEED, True) * np.exp(1j * angles)
    delta = put(c.astype(np.complex64)) @ clean
    # Match expected spread against a six-device mean. No target-dependent scale.
    rms = lambda z: z.abs().square().mean((1, 2), keepdim=True).sqrt()
    delta = delta * ((7 / 5)**.5 * rms(tx) / rms(delta).clamp_min(1.e-12))
    selected = torch.tensor(assignment(portion).tolist(), dtype=torch.bool, device=obs.device)
    owner = torch.arange(1728, device=obs.device) % 6
    baseline = common + .75 * tx[:, owner] + original
    full = torch.where(selected[None, :, None], common + delta, baseline)
    require(bool(torch.isfinite(full).all()), 'Invalid labeled waveform synthesis')
    visits = selected[ids]
    stats = dict(stable_seed=SEED, stable_per_family=selected.reshape(288, 6).sum(0).tolist(),
                 stable_visits=int(visits.sum()), stable_enrolled=int(visits[:, :72].sum()),
                 local_shrink=shrink.flatten().tolist(), stable_rms=(rms(delta)/rms(tx)).flatten().tolist())
    return full, stats


def native_loss(reader, native, references, index, tau, strength):
    """Reuse identical probes and, when possible, the same 30 practical supports."""
    require(native.shape == (882, 160) and not reader.training and strength in (0, .5, 1)
            and tau is not None, 'Expected the complete pOwn54 batch and E50 native threshold')
    if not strength:
        return native.new_zeros(()), native.new_zeros(len(COLUMNS))
    measured = native[:48]
    if references.mask[index]:
        s, a, _, g, _, _ = references.plan[index]
        practical = references.real[s, a, :, g].flatten(0, 1)
        measured = torch.cat((reader.features(practical), measured[30:]))
    value, info = boundary.boundary_loss(measured, 'brepel', tau)
    cost = strength * value
    return cost, torch.cat((info[:3], info[4:6], info.new_tensor([tau]), cost.detach()[None]))
