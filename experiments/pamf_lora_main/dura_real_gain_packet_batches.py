"""Bounded ordered overlap of LoRa practical channel simulation and inference."""

from collections import deque

import numpy as np


def _channel_chunk(render, indices, packets):
    return np.stack([render((int(i), packet)) for i, packet in zip(indices, packets, strict=True)])


def packet_batches(pool, raw, indices, batch, render=None):
    """Yield GPU-size batches while the CPU workers generate the next chunk."""
    if render is None:
        for left in range(0,len(indices),batch):
            yield raw[indices[left:left+batch]]
        return

    chunk = max(1,16//batch)*batch
    offsets = iter(range(0,len(indices),chunk))
    pending = deque()

    def submit(left):
        rows = indices[left:left+chunk]
        pending.append(pool.submit(_channel_chunk,render,rows,raw[rows]))

    for _ in range(8):
        left = next(offsets,None)
        if left is not None:
            submit(left)
    while pending:
        waves = pending.popleft().result()
        left = next(offsets,None)
        if left is not None:
            submit(left)
        for start in range(0,len(waves),batch):
            yield waves[start:start+batch]
