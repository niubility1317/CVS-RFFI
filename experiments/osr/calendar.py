"""Identity verification with two distinct transmissions per source TX/RX/day."""
import copy
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_phase2_practical.fast_transfer import to_tensor, to_numpy
from . import twins
from .portable import Membership as BaseMembership


SPACE = 'pamf-f0-2701-r69-stf-calendar-v1'
VERSION = 'osr-stf-calendar-1'
ARMS = ('quartet', 'peak_event', 'calendar_only', 'only_event', 'same_day', 'same_event',
        'cross_day', 'cross_event')
PRIMARY = 'cross_event'


def schedule(rx, day, y, seed, epochs):
    cells = [np.flatnonzero((rx == r) & (day == d) & (y == c))
             for r in (1, 3, 4, 6) for d in (1, 2, 3) for c in range(6)]
    if len(rx) != 1728 or any(len(ix) != 24 for ix in cells):
        raise ValueError('Need 24 labeled packets in each training cell')
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        ids = np.stack([rng.permutation(ix) for ix in cells]).reshape(72, 12, 2)
        for j in range(12):
            yield ids[:, j].ravel(), rng.integers(0, 2, 144), 1 + epoch % 2


def pairs(a, b, shift):
    # Each TX has two different transmissions. Always swap the packet slot.
    def split(u):
        return F.normalize(u, dim=1).reshape(4, 3, 6, 2, -1).transpose(2, 3)
    x = split(a)
    z = torch.roll(split(b).flip(2), shifts=shift, dims=1)
    return (x @ z.transpose(-1, -2)).reshape(-1, 6, 6)


def objective(a, b, shift):
    cos = pairs(a, b, shift)
    target = torch.arange(6, device=a.device).repeat(len(cos))
    forward = F.cross_entropy((cos / .1).reshape(-1, 6), target)
    reverse = F.cross_entropy((cos.transpose(1, 2) / .1).reshape(-1, 6), target)
    pos = cos.diagonal(dim1=1, dim2=2).mean()
    neg = (6 * cos.mean() - pos) / 5
    return torch.stack(((forward + reverse) / 2, pos, neg))


def train(known, rx, day, y, seed, epochs, folder, device='cuda:0'):
    t0 = perf_counter()
    torch.manual_seed(seed)
    bank = to_tensor(np.concatenate([twins.views(x) for x in known], axis=1), device, np.float32)
    net = twins.Encoder().to(device)
    models = nn.ModuleList([net, copy.deepcopy(net)])
    optimizer = torch.optim.AdamW(models.parameters(), lr=.001, weight_decay=.005)
    totals = np.zeros((2, 3))
    used = np.zeros(len(bank), int)
    history = []
    for step, (ix, side, shift) in enumerate(schedule(rx, day, y, seed, epochs), 1):
        used[ix] += 1
        row = to_tensor(ix, device, np.int64)
        parity = to_tensor(side, device, np.int64)
        batch = torch.cat((bank[row, parity], bank[row, 3-parity]))
        optimizer.zero_grad(set_to_none=True)
        stats = torch.stack([objective(*model(batch).chunk(2), offset)
                             for model, offset in zip(models, (0, shift))])
        if not torch.isfinite(stats).all():
            raise FloatingPointError('Non-finite transmission contrast')
        stats[:, 0].sum().backward()
        optimizer.step()
        totals += to_numpy(stats, np.float64)
        if step % 12 == 0:
            history.append((totals / 12).tolist())
            totals.fill(0)
            if step == 12 or step % 96 == 0:
                print('CALENDAR', step, history[-1], flush=True)
    if not np.all(used == epochs):
        raise RuntimeError('Source packet exposure changed')
    state = {k: to_numpy(v, np.float32) for k, v in models.state_dict().items()}
    if not all(np.isfinite(v).all() for v in state.values()):
        raise FloatingPointError('Non-finite transmission encoder')
    with (folder / 'encoders.npz').open('xb') as f:
        np.savez(f, space=SPACE, **state)
    return dict(steps=step, epochs=epochs, seed=seed, seconds=perf_counter()-t0,
                parameters_per_model=sum(p.numel() for p in net.parameters()),
                exposure=[[int(used.sum()), 0] for _ in models],
                trace_columns=['symmetric_ce', 'positive_cos', 'negative_cos'], trace=history)


class Extract(twins.Extract):
    space = SPACE


def source_fit(x, rx, day, y, table):
    params, info = twins.source_fit(x, rx, day, y, table)
    return params, {ARMS[twins.ARMS.index(k)]: v for k, v in info.items()}


class Calendar(twins.Twins):
    version = VERSION


class Membership(BaseMembership):
    space, version, depth, arms, primary, backend = SPACE, VERSION, twins.DEPTH, ARMS, PRIMARY, Calendar

    def identity_scores(self, h, arm):
        return h.reshape(4, -1)[ARMS.index(arm) // 2]
