import torch

from experiments.pamf_lora_main import receive_waveform_branch_train as branch
from experiments.pamf_lora_main.receive_waveform_c_prior import ConstrainedPriorRestorer, fit
from experiments.pamf_lora_main.shared_receive_waveform import SharedReceiveWaveform


class IdentityAction:
    @staticmethod
    def adjoint(residual):
        return residual


def test_constrained_prior_preserves_residual_zero_samples_with_nonzero_weights():
    torch.manual_seed(42)
    model = ConstrainedPriorRestorer().eval()
    iq = torch.randn((2, 256), dtype=torch.complex64)
    signal = iq.clone()
    signal[1, 17:30] += .2 + .3j
    with torch.no_grad():
        model.prior.out.bias.copy_(torch.tensor([1.5, -.5]))
        model.prior.out.weight.fill_(.01)
        proposal = model.prior_proposal(iq, signal, iq, IdentityAction(), iq, None)
    residual, edit = signal - iq, proposal - iq
    preserved = residual == 0
    assert torch.equal(proposal[preserved], iq[preserved])
    assert torch.all(edit[~preserved].abs() > 0)
    assert torch.all(edit.abs() <= residual.abs() + 1e-6)


def test_same_model_state_and_unit_precision_in_forward_and_branch_readouts():
    torch.manual_seed(19)
    base = SharedReceiveWaveform("one_way").eval()
    model = ConstrainedPriorRestorer().eval()
    model.load_state_dict(base.state_dict(), strict=True)
    assert tuple(model.state_dict()) == tuple(base.state_dict())
    assert sum(parameter.numel() for parameter in model.parameters()) == 359_496

    iq = torch.randn((2, 256), dtype=torch.complex64)
    with torch.no_grad():
        model.prior.out.bias.fill_(.6)
        model.estimator.core.out.bias.fill_(.2)
        model.estimator.global_head.bias[-1] = 4.
        unit = branch.forward_readouts(model, iq, "frozen")["x2"]
        spectral = branch.forward_readouts(model, iq, "spectral")["x2"]
        restored = model(iq)
    assert torch.equal(restored, unit)
    assert not torch.allclose(unit, spectral)


def test_constrained_fit_reuses_frozen_frontend_branch_and_writes_raw_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(branch, "PRETRAIN", 4)
    monkeypatch.setattr(branch, "STEPS", 8)
    monkeypatch.setattr(branch, "SNAPSHOTS", (0, 4, 8))
    torch.manual_seed(17)
    clean = torch.randn((20, 256), dtype=torch.complex64)
    signal = clean.roll(3, -1) * .75
    data = dict(clean=clean, signal=signal, observed=torch.stack((signal + .1, signal - .1), 1))
    alternate = dict(clean=clean, signal=signal * .92, observed=data["observed"] * .92)

    pretrain = tmp_path / "pretrain"
    output = tmp_path / "constrained"
    branch.pretrain(data, alternate, 20, pretrain, device="cpu")
    proof = fit(data, alternate, 20, pretrain, output, device="cpu")
    assert proof["group"] == "frozen"
    assert proof["updates"] == 4 and proof["precision_coordinate"] == "unit"
    origin = torch.load(pretrain / "step-0004.pt", weights_only=True)
    state = torch.load(output / "step-0008.pt", weights_only=True)
    for name, tensor in origin.items():
        if name.split(".")[0] in branch.FRONT_MODULES:
            assert torch.equal(state[name], tensor)
    assert not torch.equal(state["prior.out.weight"], origin["prior.out.weight"])
    ConstrainedPriorRestorer().load_state_dict(state, strict=True)
