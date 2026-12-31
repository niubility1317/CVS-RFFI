"""Measured TX contrasts shared across L domains and two-sided enrollment guards."""
import math

import numpy as np
import torch
from torch.nn import functional as F

from . import boundary
from .source import require

SEED = 2026127171
# Fraction using measured contrasts, guard on enrolled L, guard on rotating devices.
PLANS = {"toneKeep":[0,0.054,0],"tonePair":[0,0.054,0.018],"hybBase":[0.5,0,0],"hybKeep":[0.5,0.054,0],"hybPair":[0.5,0.054,0.018],"txBase":[1,0,0],"txKeep":[1,0.054,0],"txPair":[1,0.054,0.018]}
COLUMNS = ['keep_tau', 'keep_short', 'keep_overlap', 'keep_hit', 'keep_loss',
           'new_short', 'new_overlap', 'new_hit', 'new_loss', 'keep_weighted']


def coefficients(n, fraction):
    """Fix a radio, including its parent and its offsets, before drawing any channel."""
    require(n > 0 and n % 12 == 0 and fraction in (0., .5, 1.), 'Invalid family allocation')
    rng = np.random.default_rng(SEED)
    owner = np.eye(6)[np.arange(n) % 6]
    raw = rng.normal(size=(n, 6)) * (1 - owner)
    raw -= (1 - owner) * raw.sum(axis=1, keepdims=True) / 5
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    # All six centered measured identities have squared coefficient norm 5/6.
    weights = .75 * (owner - 1/6) + math.sqrt((1-.75**2)*5/6) * raw
    active = np.zeros((n//6, 6), dtype=bool)
    for j in range(6):
        active[rng.permutation(n//6)[:int(n//6*fraction)], j] = True
    return weights, active.ravel()


def profiles(cells, original, fraction):
    """Replace complete profiles. Keep the same residual and channel draws."""
    require(cells.shape == (15, 6, 256) and original.shape == (15, 1728, 256),
            'Expected the fifteen L cells and original directions')
    center = cells.mean(1, keepdim=True)
    tx = cells - center
    owner = torch.arange(1728, device=cells.device) % 6
    full = center + .75 * tx[:, owner] + original
    coeff, active = coefficients(1728, fraction)
    mask = torch.tensor(active.tolist(), dtype=torch.bool, device=cells.device)
    if fraction:
        measured = torch.tensor(coeff.tolist(), dtype=cells.dtype, device=cells.device) @ tx
        full = torch.where(mask[None, :, None], center + measured, full)
    offsets = full - center
    real_scale = tx.abs().square().mean().sqrt()
    require(float(real_scale) > 1e-7 and bool(torch.isfinite(offsets).all()), 'Degenerate L signal')
    # Same-RX/day distances, relative to measured RMS identity spread in that cell.
    distance = torch.stack([(offsets - t[:, None]).abs().square().mean(-1).sqrt()
                            for t in tx.unbind(1)], -1)
    scale = tx.abs().square().mean((-1, -2)).sqrt().clamp_min(1.e-7)
    nearest = distance.amin(-1) / scale[:, None]
    info = dict(empirical_seed=SEED, empirical_profiles=int(mask.sum()),
                empirical_fraction=fraction, empirical_by_parent=active.reshape(-1, 6).sum(0).tolist(),
                measured_rms=float(real_scale), offset_rms_ratio=float(offsets.abs().square().mean().sqrt()/real_scale),
                nearest_median=float(nearest.median()), nearest_min=float(nearest.amin()))
    return full, info


def protect(own, rival, tau):
    """Do not pull a misidentified query toward its current winning impostor."""
    right = own > rival
    low = (80 * F.relu(tau + .002 - own) * right).mean()
    high = (80 * F.relu(rival - tau + .002)).mean()
    hit = (right & (own >= tau)).float().mean()
    lost = (right & (own < tau)).float().mean()
    return low + .5 * high, torch.stack((low, high, hit, lost)).detach()


def objective(native, tau, plan, pairs=None):
    require(native.shape == (882, 160) and plan in PLANS.values(), 'Wrong native enrollment layout')
    _, known, novel = plan
    own, other = boundary.scores(native[:48])
    real, s = protect(own, other, tau)
    q = F.normalize(native[90:162], dim=-1).reshape(12, 6, 160)
    supports = F.normalize(native[522:], dim=-1).reshape(12, 6, 5, 160)
    centers = F.normalize(supports.mean(2), dim=-1)
    from .measured_pairs import replacement
    alternate = replacement(centers, pairs)
    match = (q * centers).sum(-1)
    rest = q @ centers.transpose(1, 2)
    distractor = rest.masked_fill(torch.eye(6, dtype=torch.bool, device=q.device), -torch.inf).amax(-1)
    absent = torch.maximum(distractor, (q * alternate).sum(-1))
    fresh, u = protect(match, absent, tau)
    loss = known * real + novel * fresh
    return loss, torch.cat((s.new_tensor([tau]), s, u, loss.detach().reshape(1)))
