"""Source IQ loss against the best of two fixed physical restorers per packet."""

import torch


def physical_regret(output, clean, teacher_a, teacher_b):
    error = (output - clean).abs().square().mean(-1)
    with torch.no_grad():
        best = torch.minimum((teacher_a - clean).abs().square().mean(-1),
                             (teacher_b - clean).abs().square().mean(-1))
    return (error - best).relu().mean()
