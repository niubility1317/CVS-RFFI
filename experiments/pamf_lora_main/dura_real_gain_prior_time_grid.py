"""Average the predictions of a downsampled prior at two time-grid origins."""

import torch


SHIFT = 4
EDGE_TAPER = 32


def average_time_grid(prior, features):
    base = prior(features)
    alternate = prior(features.roll(SHIFT, dims=-1)).roll(-SHIFT, dims=-1)
    index = torch.arange(features.shape[-1], device=features.device)
    distance = torch.minimum(index, features.shape[-1] - 1 - index)
    blend = .5 * ((distance - SHIFT).clamp(0, EDGE_TAPER).to(base.dtype) / EDGE_TAPER)
    return base + blend * (alternate - base)


class TwoPriorGrids:
    def prior_proposal(self, prior, features, stage):
        if stage == 0:
            return super().prior_proposal(prior, features, stage)
        return average_time_grid(prior, features)
