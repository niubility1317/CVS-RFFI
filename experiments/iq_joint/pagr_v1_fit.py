"""Selected PAGR-Net v1.0 training operations, without the research sweeps.

These are source-side library functions, not an experiment launcher. Use one
fresh worker per side. Existing N607 inputs are read-only. A refit belongs in
a new run with its own frozen predictions and independent scoring.
"""
from functools import partial
from pathlib import Path
import time

import torch

import bindings as b
import btl1_adaptive as gains
import btl1_adaptive_run as calibration
import btl1_residual_run as student
import btf23_factor as factor
import rca5_field_bridge_run as field
from fit import export, load, policy
from sfx5_asym import collect
from sfx5_mobile import size

KEY = "BAG42"
CENTER = "BLR22"


@torch.no_grad()
def btl1_moments(btf23, batches):
    """BTL1 retains both TC1 paths. Its factorization consumes only these moments."""
    return collect(btf23, batches, pairs=list(factor.pairs(btf23)), observe=btf23.prefix)


@torch.no_grad()
def build_teacher(side):
    """Optional rebuild from the validated BPD11 fit, without BTF/BTR sweeps."""
    _bind(side)
    # Gain 1.55 and both 24-wide temporal blocks are applied in memory.
    btf23 = field.from_fit(side, "BTF23").cuda()
    bank = student.bank
    ids = bank.bank.r.bank.ids_for(side)
    _check_ids(side, ids)

    def batches():
        for j in range(16):
            y, _, physical = bank.source_waves(side, j, ids)
            if len(y) != 3900 or not torch.equal(physical, bank.packet_ids(j, ids)):
                raise ValueError("Incorrect BTF23 source partition")
            for batch in y.split(24 if side == "lora" else 96):
                yield batch.cuda()

    moments = btl1_moments(btf23, batches())
    return factor.Factor("BTL1", b.N[side], btf23.cpu().state_dict(), {"moments": moments})


def _bind(side):
    if side not in b.SIDES:
        raise ValueError("Unknown native dataset")
    policy()
    if side == "wisig":
        import rx_run
        rx_run.bind()


def _check_ids(side, ids):
    order = torch.cat([student.bank.packet_ids(j, ids) for j in range(16)])
    low, count = b.ROLES[side]
    if order.numel() != 4800 or order.unique().numel() != 4800 or order.min() < low or order.max() >= low + count:
        raise ValueError("Incorrect source U assignment")


@torch.no_grad()
def assemble(center, coefficients):
    """Attach the fitted four gains without changing any BLR22 tensor."""
    if center.plan != student.q.CONFIG[CENTER] or coefficients.shape != (4, 76):
        raise ValueError("Expected BLR22 and its 4 by 76 calibration")
    model = gains.Adaptive(KEY, center.n)
    model.core.load_state_dict(center.core.state_dict(), strict=True)
    model.adjust.weight.copy_(coefficients[:, :-1])
    model.adjust.bias.copy_(coefficients[:, -1])
    return model.eval().requires_grad_(False)


def fit_selected(side, root, *, reuse_cache=True):
    """One 4800-step fit and one regression from the frozen BTL1 teacher.

    Never pair a rebuilt teacher with cached supervision from the original.
    No target access, independent gain sweep, or LoRa r01 copy is needed here.
    """
    _bind(side)
    root = Path(root)
    _check_ids(side, student.bank.bank.r.bank.ids_for(side))
    (root / side).mkdir(parents=True, exist_ok=False)
    # Both operations must consume exactly the same supervision. Never silently
    # mix old and new shards when a cache is incomplete.
    cache = student.ROOT if reuse_cache else root
    if not reuse_cache:
        for j in range(16):
            student.extract(side, j, root=root)
    source = partial(student.source, root=cache)
    student.bank.fit(side, CENTER, root=root, factory=student.q.Student,
                     recipe=student.q, signature=student.signature, validate=student.validate,
                     parent_loader=student.parent, source_loader=source,
                     full_teacher=True, accumulate=student.q.accumulate)
    path = root / side / CENTER
    meta = b.read(path / "frozen.json")
    student.validate(side, CENTER, meta)
    net = load(path / "final.pt", student.q.Student(CENTER, b.N[side])).eval().requires_grad_(False)
    start = time.monotonic()
    coeff, count = gains.fit(net.cuda(), calibration.source_batches(side, source_loader=source))
    if count != meta["source_observations"]:
        raise ValueError("Incomplete same-side calibration")
    model = assemble(net.cpu(), coeff)
    cost = size(model)
    if cost["parameters"] != 559019 or cost["real_scalars"] != meta["real_scalars"] + 304:
        raise ValueError("Incorrect PAGR-Net export")
    dest = root / side / KEY
    dest.mkdir()
    export(dest / "final.pt", model)
    meta.update(cost)
    meta.update(key=KEY, recipe=list(model.recipe), frozen_fit=str(path / "final.pt"),
                supervision_root=str(cache / side),
                new_steps=0, calibration_count=count, calibration_seconds=time.monotonic()-start,
                original_fit_seconds=meta["fit_seconds"], fit_seconds=0.,
                file_bytes=(dest / "final.pt").stat().st_size)
    b.save(dest / "frozen.json", meta)
    return dest
