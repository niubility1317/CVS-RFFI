import copy
import json

import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import receive_waveform_branch_train as train
from experiments.pamf_lora_main.shared_receive_waveform import SharedReceiveWaveform


def test_precision_loss_matches_solver_frequency_basis():
    size = 256
    t = torch.arange(size, dtype=torch.float64)
    low = torch.exp(2j * torch.pi * 3 * t / size).unsqueeze(0)
    high = torch.exp(2j * torch.pi * 70 * t / size).unsqueeze(0)
    w = torch.ones_like(low.real)
    w[..., 3] = .2
    w[..., 70] = 1.5

    torch.testing.assert_close(train.precision_loss(low, w, "time"), train.precision_loss(high, w, "time"))
    torch.testing.assert_close(
        train.precision_loss(high, w, "frequency") - train.precision_loss(low, w, "frequency"),
        torch.tensor(1.3, dtype=torch.float64),
    )


def test_branch_objectives_isolate_gradient_and_preserve_initial_forward():
    torch.manual_seed(7)
    initial = SharedReceiveWaveform("one_way")
    iq = torch.randn((2, 256), dtype=torch.complex64)
    signal = iq * .9 + .2
    reference = signal.roll(4, -1)
    actual = {}
    for group in ("front", "frozen", "joint"):
        model = copy.deepcopy(initial)
        train.select_trainable(model, group)
        loss, costs = train.branch_objective(model, iq, signal, reference, group)
        loss.backward()
        actual[group] = loss, costs, model

    assert "waveform" not in actual["front"][1]
    assert actual["front"][2].direction.out.weight.grad.abs().max() > 0
    assert all(p.grad is None for p in actual["front"][2].estimator.parameters())
    frozen, joint = actual["frozen"], actual["joint"]
    torch.testing.assert_close(frozen[0], joint[0], rtol=0, atol=0)
    for key in frozen[1]:
        torch.testing.assert_close(frozen[1][key], joint[1][key], rtol=0, atol=0)
    assert all(p.grad is None for p in frozen[2].direction.parameters())
    assert frozen[2].prior.out.weight.grad.abs().max() > 0
    assert joint[2].direction.out.weight.grad.abs().max() > 0
    for left, right in zip(frozen[2].prior.parameters(), joint[2].prior.parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad)
    assert tuple(train.forward_readouts(joint[2], iq, "joint")) == train.READOUTS


@pytest.mark.parametrize("group,unchanged", [("front", {"estimator", "prior"}), ("frozen", train.FRONT_MODULES)])
def test_shared_state_preserves_sample_order_and_frozen_parameters(tmp_path, monkeypatch, group, unchanged):
    monkeypatch.setattr(train, "PRETRAIN", 4)
    monkeypatch.setattr(train, "STEPS", 8)
    monkeypatch.setattr(train, "SNAPSHOTS", (0, 1, 2, 4, 5, 6, 8))
    torch.manual_seed(11)
    clean = torch.randn((20, 256), dtype=torch.complex64)
    signal = clean + .03
    original = {"clean": clean, "signal": signal, "observed": torch.stack((signal + .1, signal - .1), 1)}
    alternate = {"clean": clean, "signal": signal * .9, "observed": original["observed"] * .9}
    base = tmp_path / "pretrain"
    dest = tmp_path / group
    observed_schedule = []
    original_schedule = train.schedule_batch

    def capture(*args):
        result = original_schedule(*args)
        observed_schedule.append(result[0].copy())
        return result

    monkeypatch.setattr(train, "schedule_batch", capture)
    warm = train.pretrain(original, alternate, 20, base, device="cpu")
    assert {p.name for p in base.glob("step-*.pt")} == {f"step-{step:04d}.pt" for step in (0, 1, 2, 4)}
    proof = train.fork(group, original, alternate, 20, base, dest, device="cpu")
    assert {p.name for p in dest.glob("step-*.pt")} == {f"step-{step:04d}.pt" for step in (5, 6, 8)}
    reference = np.random.default_rng(train.BATCH_SEED)
    for indices in observed_schedule:
        np.testing.assert_array_equal(indices, original_schedule(reference, 5, 4, 20)[0])
    assert len(observed_schedule) == 8

    first = torch.load(base / "step-0004.pt", weights_only=True)
    final = torch.load(dest / "step-0008.pt", weights_only=True)
    for name, value in first.items():
        if name.split(".")[0] in unchanged:
            torch.testing.assert_close(final[name], value, rtol=0, atol=0)
    assert proof["loss_by_view"].keys() == warm["loss_by_view"].keys() == set(train.PAIR_TYPES)
    assert all(view["updates"] == 1 for view in proof["loss_by_view"].values())
    journal = [json.loads(line) for line in (dest / "losses.jsonl").read_text(encoding="utf-8").splitlines()]
    assert journal[-1]["loss_by_view"]["full_practical"]["view_exposures"] == 40
