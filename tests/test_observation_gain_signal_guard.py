import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as source
from experiments.pamf_lora_main.observation_gain_signal_guard import ObservationSignalGuard
from experiments.pamf_lora_main.observation_gain_train import objective
from test_observation_gain_joint_dose import config


@pytest.mark.parametrize("length", (256, 257, 8192))
def test_projected_and_equal_rms_controls_share_the_native_aperture(length):
    torch.manual_seed(163)
    signal = torch.randn(2, length, dtype=torch.complex64, requires_grad=True)
    edit = (.4 + .3j) * signal.detach() + .3 * torch.randn_like(signal)
    edit.requires_grad_()
    projected = ObservationSignalGuard("projected")
    matched = ObservationSignalGuard("matched_rms")
    q, a = projected(edit, signal), matched(edit, signal)
    torch.testing.assert_close((signal.conj() * q).mean(-1), torch.zeros(2, dtype=q.dtype), atol=2e-7, rtol=0.)
    torch.testing.assert_close(torch.linalg.vector_norm(q, dim=-1), torch.linalg.vector_norm(a, dim=-1), rtol=8e-6, atol=1e-7)
    ratio = (a * edit.conj()).mean(-1) / edit.abs().square().mean(-1)
    torch.testing.assert_close(ratio.imag, torch.zeros_like(ratio.real), atol=1e-7, rtol=0.)
    assert ((ratio.real >= 0.) & (ratio.real < 1.)).all()
    torch.testing.assert_close(projected(edit, torch.zeros_like(signal)), edit)
    q.abs().square().mean().backward()
    assert signal.grad is None
    assert edit.grad.isfinite().all()


def test_guarded_terms_modify_both_learned_observation_edits_before_the_solve():
    torch.manual_seed(163)
    base = config(source.JOINT_DOSE_RUN, "dose_source_calibrated")
    arm = config(source.SIGNAL_GUARD_RUN, "signal_projected")
    match = config(source.SIGNAL_GUARD_RUN, "signal_matched_rms")
    assert arm == {**base, "model": {**base["model"], "observation_signal_guard": "projected"}}
    assert match == {**base, "model": {**base["model"], "observation_signal_guard": "matched_rms"}}
    model = gain.ObservationGainRestorer(arm["model"])
    raw = .032 * torch.randn(2, 256, dtype=torch.complex64)
    with torch.no_grad():
        model.stage.direction.bias.fill_(.16)
        model.stage.innovation_gain.net[-1].bias.fill_(.4)
        result = model._restore(raw, capture=True, capture_joint=True)
        off = model._restore(raw, capture=True, solve_gain_mode="off")
    for stage in result.stages:
        signal = (raw - stage.trajectory[0]) / gain.rms(raw)
        for edit in (stage.noise, stage.innovation_edit):
            assert edit.abs().mean() > 1e-5
            normalized = edit / gain.rms(raw)
            torch.testing.assert_close((signal.conj() * normalized).mean(-1),
                                       torch.zeros(2, dtype=raw.dtype), atol=1e-6, rtol=0.)
        eq = stage.equation
        torch.testing.assert_close(eq.solve(eq.prior_rhs + eq.observation_rhs) * gain.rms(raw), stage.trajectory[2])
    assert all(stage.innovation_edit is None for stage in off.stages)
    assert not torch.equal(result.restored, off.restored)


@pytest.mark.parametrize("mode", ("projected", "matched_rms"))
def test_guarded_same_side_source_pair_has_finite_gradients(mode):
    torch.manual_seed(163)
    recipe = config(source.SIGNAL_GUARD_RUN, f"signal_{mode}")
    model = gain.ObservationGainRestorer(recipe["model"])
    clean, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    signal = (.91 + .14j) * clean
    noise = .18 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=signal, observed=signal[:, None] + noise, noise=noise,
                 causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=(.91 + .14j) * probe, probe_adjoint_target=(.91 - .14j) * probe)
    loss, terms = objective(model, batch, recipe["loss"])
    assert loss.isfinite() and terms["gain_residual"].isfinite()
    loss.backward()
    for param in (model.stage.innovation_gain.net[-1].weight, model.stage.direction.weight):
        assert param.grad.isfinite().all() and param.grad.norm() > 0.
