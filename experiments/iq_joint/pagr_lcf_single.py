"""Single-source LCF1 -> PAGR training library. No search or target access.

Use a fresh project worker per side and a new root. Evaluation and independent
scoring belong to the registered run. The original PGD cache is opt-in.
"""
from pathlib import Path
import torch

import bindings as b
import pagr_direct_run as direct
import pagr_edit_balance as edit
from fit import export, policy
from sfx5_mobile import size

CENTER = "C0"


@torch.no_grad()
def assemble(key, student, coeff):
    """PGD0 identifies the recipe, not a checkpoint to load."""
    if edit.ALL_RECIPES[key][0] != "PGD0" or student.plan != direct.q.base.CONFIG["BLR22"]:
        raise ValueError("Expected a direct LCF1 matched student and readout")
    if coeff.shape != (4, 76) or not coeff.isfinite().all():
        raise ValueError("Invalid four-direction affine coefficients")
    net = edit.EditBalance(key, student.n)
    net.core.load_state_dict(student.core.state_dict(), strict=True)
    net.adjust.weight.copy_(coeff[:, :-1])
    net.adjust.bias.copy_(coeff[:, -1])
    return net.eval().requires_grad_(False)


def fit_single(side, root, *, key="PGT2", reuse_cache=False):
    """Run one 4800-step source fit, one calibration, and one independent export."""
    if side not in b.SIDES or key not in edit.ALL_RECIPES or edit.ALL_RECIPES[key][0] != "PGD0":
        raise ValueError("Invalid LCF1 route")
    policy()
    if side == "wisig":
        import rx_run
        rx_run.bind()
    root = Path(root)
    (root / side).mkdir(parents=True, exist_ok=False)
    cache = direct.ROOT if reuse_cache else root
    if not reuse_cache:
        for j in range(16):
            direct.extract(side, "LCF1", j, root=root)
    direct.fit(side, CENTER, root=root, cache=cache)
    student, coeff, count, seconds = direct.calibrate(side, CENTER, root=root, cache=cache)
    net = assemble(key, student, coeff)
    path = root / side / CENTER
    meta = b.read(path / "frozen.json")
    direct.validate(side, CENTER, meta)
    if meta["parent_key"] != "LCF1" or count != meta["source_observations"]:
        raise ValueError("Wrong direct teacher or supervision count")
    dest = root / side / key
    dest.mkdir()
    export(dest / "final.pt", net)
    meta.update(**size(net), key=key, recipe=list(net.recipe), new_steps=0,
                frozen_fit=str(path / "final.pt"), supervision_root=str(cache / side),
                calibration_count=count, calibration_seconds=seconds,
                file_bytes=(dest / "final.pt").stat().st_size,
                original_fit_seconds=meta["fit_seconds"], fit_seconds=0.)
    b.save(dest / "frozen.json", meta)
    return dest
