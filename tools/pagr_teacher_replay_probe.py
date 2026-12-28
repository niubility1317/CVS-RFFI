"""Dry-run the proposed LCF1 training design. No packet manifests or model inputs.

The main-split counts are a balanced synthetic fixture. Real data need their
own role-aware loader. The optional simulation uses WiSig's crop24 tail and
the project's practical channel on synthetic 256-sample sequences only.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.cvs_sixscene_eval.views import configuration, SCENES
from leo_practical.channel import normalize_input, receiver_for_session


# 6 TX x 5 RX x 3 days x 70 labeled records. No U TX field exists.
N_L, N_U = 6300, 56700
N = N_L + N_U
EXTRA = ("noise", "session", "fresh")


def rng(seed, cycle, visit, stream):
    return np.random.default_rng(np.random.SeedSequence([seed, cycle, visit, stream]))


def groups(seed, cycle, visit):
    """Each L block crosses two TX with two RX. U only has row positions."""
    draw = rng(seed, cycle, visit, 1)
    # In each TX-by-RX cell, consume all 210 slots in a fresh permutation.
    queues = draw.permuted(np.tile(np.arange(210), (6, 5, 1)), axis=2)
    used = np.zeros((6, 5), dtype=int)
    blocks = []
    for _ in range(105):
        for a, b in draw.permutation(6).reshape(3, 2):
            receivers = draw.permutation(5)
            for r, s in zip(receivers, np.roll(receivers, -1)):
                ids = []
                for t, j in ((a, r), (a, s), (b, r), (b, s)):
                    ids.append((t * 5 + j) * 210 + queues[t, j, used[t, j]])
                    used[t, j] += 1
                blocks.append(draw.permutation(ids))
    labeled = np.asarray(blocks)
    assert np.all(used == 210)
    assert np.all(np.diff(np.sort(labeled // 210, axis=1), axis=1) > 0)
    for a in (labeled // 1050, labeled // 210 % 5):
        assert np.all((np.diff(np.sort(a, axis=1), axis=1) > 0).sum(1) == 1)
    # One random L block, nine U blocks per logical batch. Shuffle the blocks.
    unlabeled = draw.permutation(np.arange(N_L, N)).reshape(-1, 9, 4)
    batches = np.concatenate([draw.permutation(labeled)[:, None], unlabeled], axis=1)
    order = draw.random(batches.shape[:2]).argsort(1)
    grid = np.take_along_axis(batches, order[:, :, None], axis=1)
    assert np.array_equal(np.sort(grid.ravel()), np.arange(N))
    return grid.reshape(-1, 4)


@dataclass
class Plan:
    ids: np.ndarray
    scene: np.ndarray
    channel: np.ndarray
    session: np.ndarray
    noise: np.ndarray
    extra: np.ndarray


def schedule(seed, cycle, visit):
    ids = groups(seed, cycle, visit)
    # Private scene deck has no prescribed ordering. A separate shared draw
    # and a third randomly assigned view prevent a fixed six-scene cycle.
    deck = rng(seed, cycle, 0, 2).permuted(np.tile(np.arange(6), (N, 1)), axis=1)
    draw = rng(seed, cycle, visit, 3)
    scene = np.empty((*ids.shape, 3), dtype=int)
    scene[:, :, 0] = draw.integers(6, size=(len(ids), 1))
    scene[:, :, 1] = deck[ids, visit]
    scene[:, :, 2] = draw.integers(6, size=ids.shape)
    extra = draw.choice(3, size=ids.shape, p=(.5, .25, .25))
    parent = draw.integers(2, size=ids.shape)

    def seeds(stream):
        return rng(seed, cycle, visit, stream).integers(
            0, 2**63, size=scene.shape, dtype=np.uint64)

    channel, session, noise = seeds(4), seeds(5), seeds(6)
    for x in (channel, session):
        x[:, :, 0] = x[:, :1, 0]
    for x, mask in ((scene, extra < 2), (channel, extra < 2), (session, extra == 0)):
        reference = np.take_along_axis(x, parent[:, :, None], axis=2)[:, :, 0]
        x[:, :, 2][mask] = reference[mask]
    # The three slots are relationship metadata. Scatter before any model call.
    return Plan(ids, scene, channel, session, noise, extra)


def summary(seed, cycle):
    histogram = np.zeros((N, 6), dtype=int)
    hist_extra = np.zeros(3, dtype=int)
    total_channels, total_noise = [], []
    for visit in range(6):
        plan = schedule(seed, cycle, visit)
        np.add.at(histogram, (plan.ids[:, :, None], plan.scene), 1)
        hist_extra += np.bincount(plan.extra.ravel(), minlength=3)
        total_channels.append(np.concatenate([
            plan.channel[:, 0, 0], plan.channel[:, :, 1].ravel(),
            plan.channel[:, :, 2][plan.extra == 2]]))
        total_noise.append(plan.noise.ravel())
    for buffers in (total_channels, total_noise):
        flat = np.concatenate(buffers)
        assert len(np.unique(flat)) == len(flat)
    assert histogram.min() >= 1 and np.all(histogram.sum(1) == 18)
    labeled = histogram[:N_L].reshape(6, 5, 210, 6)
    by_tx = labeled.sum((1, 2))
    by_rx = labeled.sum((0, 2))

    def gap(counts):
        freq = counts / counts.sum(1, keepdims=True)
        return float(100 * np.ptp(freq, axis=0).max())

    return dict(anchor_slots=N, labeled_slots=N_L, visits=6,
                observations=int(histogram.sum()), labeled_blocks=N_L // 4 * 6,
                shared_and_private_and_fresh_draws=sum(map(len, total_channels)),
                extra=dict(zip(EXTRA, hist_extra.tolist())),
                all_scenes_by_slot=int(np.all(histogram > 0, axis=1).sum()),
                scene_counts=dict(zip(SCENES, histogram.sum(0).tolist())),
                max_scene_spread_tx_pp=gap(by_tx), max_scene_spread_rx_L_pp=gap(by_rx))


def physics(seed, cycle, tail_dir):
    sys.path.insert(0, str(tail_dir))
    from tail import ResidualChannel
    from dataclasses import asdict

    count = Counter()
    locks = Counter()
    states = Counter()
    sensitivity = {s: [] for s in SCENES}
    selected = []
    for visit in range(6):
        plan = schedule(seed, cycle, visit)
        for k in range(6):
            # Select two L and two U blocks per scene per visit.
            for is_labeled in (True, False):
                ids = np.flatnonzero((plan.scene[:, 0, 0] == k) &
                                     ((plan.ids[:, 0] < N_L) == is_labeled))
                assert len(ids) >= 2
                selected.extend((plan, int(j)) for j in ids[:2])

    def render(plan, g, i, v, x):
        ix = g, i, v
        cfg = configuration(SCENES[plan.scene[ix]])
        rx = receiver_for_session(cfg, int(plan.session[ix]), "synthetic")
        c = ResidualChannel(cfg, int(plan.channel[ix]), rx)
        c.latent.rngs["noise"] = np.random.default_rng(int(plan.noise[ix]))
        y, meta, trace = c.process(x, return_traces=True)
        assert y.shape == (280,) and np.isfinite(y[24:280]).all()
        return y[24:280], trace, asdict(rx), meta

    for plan, g in selected:
        base = None
        for i, slot in enumerate(plan.ids[g]):
            src = rng(seed, cycle, int(slot), 7)
            # Synthetic periodic wave + independent component; not WiSig data.
            a = src.normal(size=(2, 276))
            z = a[0] + 1j*a[1]
            x = normalize_input(np.resize(z[:20], 256) + .08*z[20:])[0]
            waves = [render(plan, g, i, v, x) for v in range(3)]
            for _, _, _, meta in waves:
                locks[meta["receiver_lock_status"]] += 1
                states[meta["state_start"]] += 1
            if base is not None:
                assert np.array_equal(base[1]["propagation_kernel"], waves[0][1]["propagation_kernel"])
                assert base[2] == waves[0][2]
                assert not np.array_equal(base[1]["pre_agc_noise"], waves[0][1]["pre_agc_noise"])
            else:
                base = waves[0]
                # Counterfactual: same link, opposite small AM-to-PM changes.
                # Analyse only the noiseless pre-AGC trace, after a shared
                # least-squares complex scalar. No such oracle at inference.
                y0 = base[1]["pre_agc_signal"][24:]
                gain = np.vdot(y0, x) / np.vdot(y0, y0)
                amp = abs(x)**2
                phase = amp - np.average(amp, weights=amp)
                phase *= .01 / np.std(phase)
                left, right = x * np.exp(1j*phase), x * np.exp(-1j*phase)
                t = [render(plan, g, i, 0, q)[1] for q in (left, right)]
                for trace in t:
                    assert np.array_equal(trace["propagation_kernel"], base[1]["propagation_kernel"])
                dx = left - right
                dy = t[0]["pre_agc_signal"][24:] - t[1]["pre_agc_signal"][24:]
                ratio = np.linalg.norm(dx - gain*dy) / np.linalg.norm(dx)
                sensitivity[base[3]["scenario"]].append(float(ratio))
            e = int(plan.extra[g, i])
            count[EXTRA[e]] += 1
            prop_ids = plan.channel[g, i]
            assert prop_ids[0] != prop_ids[1]
            if e < 2:
                j, = np.flatnonzero(prop_ids[:2] == prop_ids[2])
                _, t0, r0, _ = waves[j]
                _, t1, r1, _ = waves[2]
                assert np.array_equal(t0["propagation_kernel"], t1["propagation_kernel"])
                assert not np.array_equal(t0["pre_agc_noise"], t1["pre_agc_noise"])
                if e == 0:
                    assert r0 == r1 and np.array_equal(t0["pre_agc_signal"], t1["pre_agc_signal"])
                else:
                    assert r0 != r1
            else:
                assert prop_ids[2] not in prop_ids[:2]
        y2 = render(plan, g, i, 2, x)[0]
        assert np.array_equal(y2, waves[2][0])
    assert len(count) == 3
    ratios = np.array(list(sensitivity.values()))
    assert ratios.shape == (6, 24) and np.isfinite(ratios).all()
    return dict(blocks=len(selected), primary_renders=sum(locks.values()),
                perturbation_renders=2*len(selected),
                ideal_edit_difference_ratio=dict(
                    overall_p10_p50_p90=np.percentile(ratios, [10, 50, 90]).tolist(),
                    scene_medians=dict(zip(SCENES, np.median(ratios, axis=1).tolist()))),
                exact_rechecks=len(selected), checks=dict(count), states=dict(states), locks=dict(locks))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--cycle", type=int, default=0)
    ap.add_argument("--tail-dir", type=Path, help="Folder containing the WiSig crop24 tail.py")
    args = ap.parse_args()
    result = {"scope": "synthetic_only", "seed": args.seed, "cycle": args.cycle,
              "schedule": summary(args.seed, args.cycle)}
    if args.tail_dir:
        result["physical_checks"] = physics(args.seed, args.cycle, args.tail_dir)
    print(json.dumps(result, indent=2, allow_nan=False))
