"""Source-only cross-fitted audit of nearby and distant correction directions."""

import argparse
from pathlib import Path

import torch

from .factorized_iq_study import bank
from .source_pair_consistency_study import NATIVE, PAIR_RUN, covered_indices


WIDTHS = (16, 32, 64, 128)
DOSES = (.003, .012)
MODES = ("near_match", "far_match", "far_verified")
GROUPS = ("all_matched", "verified_above_085")


def match_coefficients(windows, fold):
    x = windows[..., fold]
    energy = x.abs().square().sum(-1).clamp_min(1e-10)
    dot = x @ x.conj().transpose(-1, -2)
    coherence = dot.abs() / (energy[..., None] * energy[:, None, :]).sqrt()
    angle = dot / dot.abs().clamp_min(1e-10)
    gain = (dot.abs() / energy[:, None, :]).clamp(.5, 2.)
    return gain * angle, coherence


def verify(windows, fold, coefficients):
    x = windows[..., fold]
    energy = x.abs().square().sum(-1)
    dot = x @ x.conj().transpose(-1, -2)
    predicted = coefficients.abs().square() * energy[:, None, :]
    error = (energy[..., None] + predicted - 2 * (coefficients.conj() * dot).real).clamp_min(0.)
    return 1. - error / (energy[..., None] + predicted).clamp_min(1e-10)


def donor(x, score, coefficients, available):
    index = score.masked_fill(~available, -torch.inf).argmax(-1, keepdim=True)
    coeff = coefficients.gather(-1, index)
    samples = x.gather(1, index.expand(-1, -1, x.shape[-1]))
    return samples * coeff, index


def diagnostics(y, z, width):
    """Return per-physical-packet numerators, denominators and usable sample counts."""
    y = y.unflatten(-1, (-1, width))
    z = z.unflatten(-1, (-1, width))
    count = y.shape[1]
    index = torch.arange(count, device=y.device)
    gap = (index[None] - index[:, None]).abs()
    near = (gap >= 1) & (gap <= 2)
    far = gap >= 3
    support = near.any(-1) & far.any(-1)
    total = torch.zeros((len(y), len(GROUPS), 4 + len(MODES) * (len(DOSES) + 2)), device=y.device)
    if not bool(support.any()):
        return total

    # Estimate alignment on all even samples. Use one odd fold to select a donor
    # and the complementary odd fold to measure the edit. Then swap parity and folds.
    for parity in (0, 1):
        coeff, score = match_coefficients(y, slice(parity, None, 2))
        for check in (1 - parity, 3 - parity):
            check_fold = slice(check, None, 4)
            test_fold = slice((check + 2) % 4, None, 4)
            verification = verify(y, check_fold, coeff)
            current = y[..., test_fold]
            clean = z[..., test_fold]
            residual = clean - current
            close, _ = donor(current, score, coeff, near)
            distant, _ = donor(current, score, coeff, far)
            credible, chosen = donor(current, .5 * score + .5 * verification, coeff, far)
            proposals = (close, distant, credible)
            vectors = [v - current for v in proposals]
            lengths = [v.abs().square().sum(-1).sqrt() for v in vectors]
            support_here = support & torch.stack([n > 1e-7 for n in lengths]).all(0)
            target_energy = residual.abs().square().sum(-1)
            radius = current.abs().square().sum(-1).sqrt()
            live = support_here & (target_energy > 1e-10) & (radius > 1e-7)
            verified = verification.gather(-1, chosen).squeeze(-1) >= .85
            active = torch.stack((live, live & verified), 1)
            total[..., 0] += (target_energy[:, None] * active).sum(-1)
            total[..., 1] += active.sum(-1)
            total[..., 2] += (clean.abs().square().sum(-1)[:, None] * active).sum(-1)
            total[..., 3] += support.sum()
            for j, (v, n, sample) in enumerate(zip(vectors, lengths, proposals, strict=True)):
                start = 4 + j * (len(DOSES) + 2)
                direction = v / n.clamp_min(1e-7)[..., None]
                projection = (direction.conj() * residual).sum(-1).real
                for k, dose in enumerate(DOSES):
                    length = dose * radius
                    benefit = 2. * length * projection - length.square()
                    total[..., start + k] += (benefit[:, None] * active).sum(-1)
                total[..., start + len(DOSES)] += ((projection[:, None] > 0.) & active).sum(-1)
                donor_error = (sample - clean).abs().square().sum(-1)
                total[..., start + len(DOSES) + 1] += (donor_error[:, None] * active).sum(-1)
    return total


def calculate(data, rows):
    if data["observed"].shape[1] != 2 or data["observed"].shape[2] != data["signal"].shape[1]:
        raise ValueError("Expected two independent simulator noise views of the same received signal")
    columns = []
    for indices in rows.split(8):
        y = data["observed"][indices]
        z = data["signal"][indices]
        a = torch.stack([diagnostics(y[:, view], z, width) for width in WIDTHS for view in (0, 1)])
        if not bool(a.isfinite().all()):
            raise ValueError("Nonfinite peer window audit")
        columns.append(a)
    return torch.cat(columns, dim=1).unflatten(0, (len(WIDTHS), 2))


def run(project, side, output):
    data, _, reserved = bank(project, side)
    train, held = covered_indices(project, side, data["causal"], reserved, shared_geometry=True,
                                  expanded_source=True)
    if (len(train), len(held), data["signal"].shape[1]) != (10800, 360, NATIVE[side][0]):
        raise ValueError("Unexpected same-side source contract")
    print("PEER_SUPPORT_SOURCE_ROWS", side, len(held), flush=True)
    metrics = calculate(data, held)
    with output.open("xb") as handle:
        torch.save(dict(side=side, source=PAIR_RUN, widths=WIDTHS, modes=MODES, doses=DOSES, groups=GROUPS,
                        timing=data["causal"][held].bool(), metrics=metrics), handle)
    print("PEER_SUPPORT_COMPLETE", side, list(metrics.shape), flush=True)


def smoke():
    torch.manual_seed(42)
    template = torch.randn(2, 32, dtype=torch.complex64)
    truth = template.repeat(1, 8)
    received = truth + .2 * torch.randn_like(truth)
    result = diagnostics(received, truth, 32)
    assert bool((result[:, 0, :2] > 0).all() and (result[:, 0, [4, 8, 12]] > 0).all())
    assert bool((result[:, 1, 1] <= result[:, 0, 1]).all())
    assert not bool(diagnostics(received, truth, 128).any())
    y = torch.randn(2, 4, 32, dtype=torch.complex64)
    coeff, score = match_coefficients(y, slice(0, None, 2))
    x = y[..., 1::4]
    direct = 1. - (x[:, :, None] - coeff[..., None] * x[:, None, :]).abs().square().sum(-1) / (
        x[:, :, None].abs().square().sum(-1) + (coeff[..., None] * x[:, None, :]).abs().square().sum(-1)
    )
    torch.testing.assert_close(verify(y, slice(1, None, 4), coeff), direct, atol=5e-7, rtol=1e-5)
    print("PEER_SUPPORT_MATCHED_DIRECTION_SMOKE_PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", choices=(*NATIVE, "smoke"))
    parser.add_argument("project", nargs="?", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.side == "smoke":
        smoke()
    else:
        run(args.project, args.side, args.output)
