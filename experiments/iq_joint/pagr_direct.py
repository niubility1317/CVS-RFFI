"""One-stage PAGR students from three independent same-side teacher checkpoints."""
from functools import partial
from types import SimpleNamespace

import torch
from torch.nn import functional as F

import btl1_adaptive as adaptive
import btl1_residual as base
from lcd6_shared import summary
from panel import PAGR_DIRECT_ARMS as KEYS

TEACHERS = ("LCF1", "SFX5", "RCA5")
UPSTREAM = dict(zip(TEACHERS, (0, 4800, 5056)))
RECIPES = {
    "matched": {},
    "response": dict(response=2.5, paired=.008),
    "repair": dict(response=1.5, paired=.008, repair=.025),
    "render": dict(response=1.5, paired=.008, repair=.025, edit_gain=.4),
}
GAINS = ((1., 1.4, .5), (1., 1.4, 1.), (1., 1.2, .5),
         (1., 1.6, .5), (1.08, 1.4, .5), (1., 1., .5))
# Place the three routes next to one another for each loss, including in the queue.
FITS = {f"C{i}": (teacher, style) for i, (teacher, style) in
        enumerate((t, s) for s in RECIPES for t in TEACHERS)}
CONFIG = dict(zip(KEYS, ((center, *gain) for center in FITS for gain in GAINS), strict=True))
NAMES = base.NAMES
groups = base.groups


def group_keys(group):
    if group not in range(len(FITS)):
        raise ValueError("Unknown PAGR fit")
    return KEYS[6*group:6*group+6]


def library(model, teacher):
    if teacher not in TEACHERS:
        raise ValueError(teacher)
    parent = model.parent if teacher == "LCF1" else model.base
    lib = parent.parent.library.base.base
    tc = lib.unit.spectral.base if teacher == "LCF1" else lib.tc
    return lib, tc.prior


def student(center, n, teacher):
    _, prior = library(teacher, FITS[center][0])
    return base.Student("BLR22", n, SimpleNamespace(prior=prior))


def accumulate(net, center, aux, data, reader, transform, side, progress):
    fn = partial(base.objective, **RECIPES[FITS[center][1]])
    return base.axial.timing.freq.prior.accumulate(
        net, "BLR22", aux, data, reader, transform, side, progress, objective_fn=fn)


@torch.no_grad()
def targets(model, teacher, y):
    """Tap the first native observation, cycle tensor, editor and final IQ in one pass."""
    lib, prior = library(model, teacher)
    saved = {}
    edits = []

    def context(_, args, out):
        if "initial" not in saved:
            saved.update(initial=args[1], logit=args[2], observation=out)

    def cycle(_, args, out):
        if "cycle" not in saved:
            h = out.flatten(2)[:, :, :y.size(1)//4].transpose(1, 2)
            saved["cycle"] = h.reshape(len(y), 16, -1, 64, 2).mean((2, 4))

    def anchor(_, args, out):
        if "tc" not in saved:
            saved.update(tc=out[0], anchor=out[1][:, -1])

    def edit(_, args, out):
        if "tc" in saved:
            return
        if teacher == "LCF1":
            edits.append(summary(out))
        else:
            edits.append(args[0].reshape(len(y), 16, -1, 64, 2).mean((2, 4)))

    if teacher == "LCF1":
        taps = [m.fuse for m in lib.unit.spectral.edits] + [m.combine for m in lib.unit.edits]
    else:
        taps = [lib.net.branches]
    hooks = [prior.base.context.register_forward_hook(context),
             prior.cycle.layers[-1].register_forward_hook(cycle),
             lib.register_forward_hook(anchor)]
    hooks.extend(module.register_forward_hook(edit) for module in taps)
    try:
        saved["final"] = model(y)
    finally:
        for h in hooks:
            h.remove()
    if len(edits) != (12 if teacher == "LCF1" else 1):
        raise ValueError("Missing teacher editor taps")
    edit64 = F.adaptive_avg_pool1d(torch.cat(edits, -1), 64)
    saved["features"] = torch.cat((saved.pop("cycle"), edit64), -1)
    return saved


class Direct(adaptive.Adaptive):
    def __init__(self, key, n):
        # Only the PAGR architecture is instantiated. No BAG42 weights are read.
        super().__init__("BAG42", n)
        self.recipe = CONFIG[key]


@torch.no_grad()
def grouped(models, y):
    first = next(iter(models.values()))
    if any(m.recipe != CONFIG[k] or m.recipe[0] != first.recipe[0] for k,m in models.items()):
        raise ValueError("Mixed teacher or fit")
    parts = adaptive.packet(first, y)
    return {k: adaptive.render(parts, m.adjust, m.recipe) for k,m in models.items()}
