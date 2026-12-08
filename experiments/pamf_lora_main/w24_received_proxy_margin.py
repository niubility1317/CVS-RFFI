"""Signed waveform supervision from a frozen, unlabeled source packet comparator."""

import torch


def hard_negatives(query, bank, same_receiver):
    """Look up other source packets in the current receiver's bank."""
    excluded = ~same_receiver | torch.eye(len(query), device=query.device, dtype=torch.bool)
    index = (query @ bank.T).masked_fill(excluded, -torch.inf).argmax(-1)
    return bank[index]


def real_inner(a, b):
    return (a.conj() * b).real.flatten(1).sum(-1)


def proxy_direction(encoder, anchor, exact, same_packet, rival):
    """Average the source packet comparison's waveform gradient along the exact path."""
    contrast = same_packet - rival
    with torch.enable_grad():
        points = [anchor.lerp(exact, t).detach().requires_grad_() for t in (0., .5, 1.)]
        margins = [(encoder(point) * contrast).sum() for point in points]
        start, middle, end = torch.autograd.grad(margins, points)
    direction = (start + 4 * middle + end) / 6
    norm = real_inner(direction, direction).sqrt().clamp_min(1e-12)
    return direction / norm[:, None, None]


def signed_margin_loss(estimate, anchor, exact, direction):
    target = real_inner(exact - anchor, direction)
    predicted = real_inner(estimate - anchor, direction)
    total = real_inner(exact - anchor, exact - anchor)
    scale = target.square() + .0003 * total + 1e-8
    return ((predicted - target).square() / scale).mean()
