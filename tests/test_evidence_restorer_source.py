"""Focused source-release checks for the new recovery matrix."""

import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import evidence_restorer_source as run
from experiments.pamf_lora_main.evidence_restorers import METHODS, Restorer


@pytest.mark.parametrize("side", ["wisig", "lora"])
def test_native_shapes_and_finite_source_gradients(side):
    torch.set_num_threads(2)
    torch.manual_seed(19)
    length = run.NATIVE_LENGTH[side]
    clean = torch.randn(2, length, dtype=torch.complex64)
    signal = 0.8 * torch.roll(clean, 1, dims=-1)
    observed = signal + 0.15 * torch.randn_like(signal)
    for method in METHODS:
        model = Restorer(method)
        loss = model.loss(observed, clean, signal, side)
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert torch.isfinite(loss) and gradients, method
        assert all(torch.isfinite(grad).all() for grad in gradients), method
        assert sum(float(grad.abs().sum()) for grad in gradients) > 0, method
        with torch.no_grad():
            output = model.eval()(observed, side)
        assert output.shape == observed.shape and output.dtype == observed.dtype, method
        assert torch.isfinite(output).all(), method


def test_independent_scoring_requires_both_matrices(tmp_path, monkeypatch):
    from experiments.pamf_lora_main import unified_inherited_v_truth as truth

    def fail_if_opened(*args, **kwargs):
        pytest.fail("scorer touched truth without two complete source prediction matrices")

    monkeypatch.setattr(truth, "source_truth", fail_if_opened)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    run.write(tmp_path / "state.json", {"status": "RUNNING"})
    runtime = {"project": str(tmp_path), "run_root": str(tmp_path)}
    with pytest.raises(ValueError, match="both frozen"):
        run.score(runtime)
    run.atomic(tmp_path / "state.json", {"status": "PREDICTIONS_FROZEN"})
    with pytest.raises(FileNotFoundError):
        run.score(runtime)


def test_paired_delta_counts_repair_and_harm():
    x = np.array([[True, True, False, True], [True, False, False, False]])
    y = np.array([[True, False, True, False], [True, True, False, True]])
    got = run.paired(x, y, np.array([[0, 1, 2, 3]]))
    assert (got["net"], got["fixed"], got["harmed"]) == (-1, 2, 3)
    assert got["ci95_pp"] == [-12.5, -12.5]
