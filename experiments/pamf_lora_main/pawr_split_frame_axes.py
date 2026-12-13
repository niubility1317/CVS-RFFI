"""Hold tracking fixed and compare different phase and radial subspaces for the two arms."""
import argparse
import math
from pathlib import Path

import torch
from torch import nn

from . import pawr_split_carrier_frames as c

TAG = "PAWR_FRAME_AXES"
VARIANTS = ("expanded", "swapped", "diagonal", "adaptive")


def features(states, ref):
    """Use only the aligned input and current reference, never a dataset key or peer stage."""
    x, z = [c.h.window(channel/c.r.rms(channel)) for channel in (states[:, 0], ref)]
    fields = []
    for a, b in ((x, z), (z[..., 1:], z[..., :-1]), (x[..., 1:], x[..., :-1])):
        cross = (a*b.conj()).mean(-1, True)/(c.r.rms(a)*c.r.rms(b))
        fields.extend((cross.real, cross.imag, cross.abs()))
    fields.extend((c.r.rms(x), c.r.rms(z), c.r.rms(x-z), x.abs().amax(-1, True), z.abs().amax(-1, True)))
    masks = torch.cat(fields, -1)
    return torch.cat((masks.mean(1), masks.std(1, unbiased=False)), -1)


class OrientedPair(c.SpectralPair):
    def __init__(self, policy):
        super().__init__("tracked")
        if policy not in VARIANTS[1:]:
            raise ValueError("Unknown frame assignment")
        self.policy = policy
        if policy == "adaptive":
            self.controller = nn.Sequential(nn.Linear(28, 32), nn.SiLU(), nn.Linear(32, 1))
            nn.init.zeros_(self.controller[-1].weight)
            nn.init.zeros_(self.controller[-1].bias)

    def angle(self, states, ref):
        return self.controller(features(states, ref)).sigmoid().view(-1, 1, 1)*(math.pi/2)

    def directions(self, states, ref):
        if self.policy == "swapped":
            return 1., -1j
        if self.policy == "diagonal":
            g = complex(1., -1.)/math.sqrt(2.)
        else:
            theta = self.angle(states, ref)
            g = torch.polar(torch.ones_like(theta), -theta)
        return 1j*g, g


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("scan",))
    ap.add_argument("side", choices=("wisig", "lora"))
    ap.add_argument("project", type=Path)
    ap.add_argument("run", type=Path)
    cfg = ap.parse_args()
    destination = cfg.run/cfg.side
    if any(destination.glob("*.pt")) or any(destination.glob("*.json")):
        raise FileExistsError("Existing output")
    c.run(cfg.project, cfg.side, destination, network=OrientedPair, variants=VARIANTS, tag=TAG, measure_angle=True)
    print(TAG+"_U_COMPLETE", cfg.side, flush=True)
