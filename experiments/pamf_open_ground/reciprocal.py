"""Paired enrollment on independent synthetic families with two reciprocal galleries."""
import numpy as np
import torch
from torch.nn import functional as F

from . import analytic_pool as pool
from .source import require
from .worker import array

GROUPS = 10
PLANS = {"raw18":[0.018,0,0,0],"raw54":[0.054,0,0,0],"raw162":[0.162,0,0,0],"badRaw54":[0.054,0,0,1],"rel54":[0.054,1,0,0],"rel162":[0.162,1,0,0],"badRel54":[0.054,1,0,1],"gateRel54":[0.054,1,0.018,0]}
COLUMNS = ['pair_near', 'pair_far', 'pair_gate', 'pair_ordered', 'pair_accept',
           'pair_reject', 'pair_both', 'pair_identity', 'pair_far_reject', 'pair_added']


def reciprocal(index, flip):
    # The first 6 queries K and the next 6 U are matched siblings. All 36
    # independent queries stay in the task. The two 5-shot galleries are disjoint.
    require(index.shape[1:] == (pool.PER_STEP, 66), 'Expected original analytic tasks')
    ids = index[:, :GROUPS]
    left = ids[:, :, :30]
    radio = left // 11 % 36
    right = left + ((radio + 18) % 36 - radio) * 11
    q = ids[:, :, 30:]
    matched = np.concatenate((left[:, :, ::5], right[:, :, ::5]), axis=2)
    require(np.array_equal(matched // 11 % 36, q[:, :, :12] // 11 % 36)
            and np.array_equal(matched // 11 // 36 // 6, q[:, :, :12] // 11 // 36 // 6)
            and np.all(matched // 11 // 36 % 6 != q[:, :, :12] // 11 // 36 % 6),
            'Unpaired alternate gallery')
    if flip:
        q = np.concatenate((q[:, :, 6:12], q[:, :, :6], q[:, :, 12:]), axis=2)
    return np.concatenate((left, right, q), axis=2)


class Bank(pool.Bank):
    def __init__(self, steps, device, flip):
        super().__init__(steps, device, False)
        indices = reciprocal(array(self.index), flip)
        q = indices[:, :, 60:]
        registered = indices[:, :, :60:5]
        counts = np.bincount(((registered // 11 // 36 // 6) * 36 + registered // 11 % 36).ravel(),
                             minlength=pool.POOLS * 36)
        require(counts.min() > 0 and (q % 11 >= 5).all(), 'Missing reciprocal identities')
        self.info = dict(seed_start=pool.START, populations=pool.POOLS, profiles=pool.POOLS * 36,
                         steps=steps, per_step=GROUPS, support=steps * GROUPS * 60,
                         enrolled=steps * GROUPS * 12, near_outside=steps * GROUPS * 12,
                         far_outside=steps * GROUPS * 24,
                         distinct_queries=int(np.unique(q).size),
                         min_enrollments=int(counts.min()), max_enrollments=int(counts.max()),
                         flip=flip, scenarios=np.bincount((q[:, :, 0] % 11 - 5).ravel()).tolist())
        self.index = torch.utils.dlpack.from_dlpack(indices).to(device)


def order_cost(g, u, relative):
    if relative:
        # Compare displacement as a fraction of the two distances. Stabilize
        # only the denominator; gradients reach the probe and both centroids.
        return F.softplus(4 * ((u - g) / (2 - g - u).clamp_min(1.e-4) + .1))
    return F.softplus(80 * (u - g + .01))


def objective(z, tau, weights):
    w, relative, cal, _ = weights
    require(z.shape == (GROUPS * 96, 160), 'Missing reciprocal probes')
    h = F.normalize(z, dim=1).reshape(GROUPS, 96, 160)
    gallery = F.normalize(h[:, :60].reshape(GROUPS, 2, 6, 5, 160).mean(3), dim=-1)
    probes = h[:, 60:72].reshape(GROUPS, 2, 6, 160)
    sim = probes @ gallery.transpose(-1, -2)
    g = sim.diagonal(dim1=-2, dim2=-1)
    rival = sim.masked_fill(torch.eye(6, device=z.device, dtype=torch.bool), -torch.inf).amax(-1)
    sibling = (probes * gallery.flip(1)).sum(-1)
    u = torch.maximum(sibling, rival)
    # Both galleries see each remaining unrelated identity as unregistered.
    far = (h[:, None, 72:] @ gallery.transpose(-1, -2)).amax(-1)
    near_loss = order_cost(g, u, relative).mean()
    far_loss = order_cost(g[..., None], far.unsqueeze(-2), relative).mean()
    threshold = .5 * (F.softplus(80 * (tau - g)).mean() + F.softplus(80 * (u - tau)).mean())
    loss = w * (.8 * near_loss + .2 * far_loss) + cal * threshold
    accepted = (g > rival) & (g >= tau)
    rejected = u < tau
    stats = torch.stack([near_loss, far_loss, threshold, (g > u).float().mean(),
                         accepted.float().mean(), rejected.float().mean(),
                         (accepted & rejected).float().mean(), (g > sibling).float().mean(),
                         (far < tau).float().mean(), loss])
    return loss, stats.detach()
