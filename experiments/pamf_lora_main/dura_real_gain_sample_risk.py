"""Worst-packet source-IQ regret relative to fixed DURA."""

import torch


def source_sample_regret(candidate, dura, clean):
    error = (candidate-clean).abs().square().mean(-1)
    reference = (dura-clean).abs().square().mean(-1).detach()
    regret = (error-reference).relu()
    count = max(1, (len(regret)+3)//4)
    return regret.mean() + regret.topk(count).values.mean()
