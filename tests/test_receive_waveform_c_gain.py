import json

import torch

from experiments.pamf_lora_main import receive_waveform_c_gain as gain
from experiments.pamf_lora_main.shared_iq_restorer import power
from experiments.pamf_lora_main.shared_receive_waveform import BANDS, SharedReceiveWaveform


def test_withdrawal_returns_original_iq_and_preserves_direction():
    torch.manual_seed(11)
    base = SharedReceiveWaveform("one_way")
    with torch.no_grad():
        base.direction.out.weight.normal_(std=.025)
    iq = torch.randn((2, 256), dtype=torch.complex64) * 1.7
    branches = {mode: gain.WithdrawableGain(mode, base) for mode in gain.MODES}
    for branch in branches.values():
        with torch.no_grad():
            branch.head[-1].bias.fill_(-2.)
    withdrawn, dose, coarse = branches["withdraw"].readout(iq)
    bounded, lower, same_coarse = branches["bounded"].readout(iq)
    torch.testing.assert_close(withdrawn, iq, rtol=0, atol=0)
    torch.testing.assert_close(dose, torch.zeros_like(dose), rtol=0, atol=0)
    torch.testing.assert_close(lower, torch.full_like(lower, .5), rtol=0, atol=0)
    torch.testing.assert_close(coarse, same_coarse, rtol=0, atol=0)
    torch.testing.assert_close(bounded, iq + .5 * (coarse - iq))
    assert not any(param.requires_grad for param in branches["withdraw"].base.parameters())


def test_compressed_objective_matches_direct_waveform_loss_and_gradient():
    torch.manual_seed(37)
    model = gain.WithdrawableGain("withdraw")
    with torch.no_grad():
        model.base.direction.out.weight.normal_(std=.02)
    iq = torch.randn((3, 256), dtype=torch.complex64)
    signal = iq + .1 * torch.randn_like(iq)
    cached = gain.compress_pair(model, iq, signal)
    direction, _, scale, _ = model.direction_and_features(iq)
    dosage = (torch.rand((3, BANDS)) * 1.75).requires_grad_()
    compressed = gain.compressed_objective(dosage, cached, clean=False)[0]
    restored = gain.apply_dose(iq, direction, dosage, scale)
    direct = (power((restored - signal) / scale) / power(signal / scale).clamp_min(.01)).mean()
    torch.testing.assert_close(compressed, direct)
    torch.testing.assert_close(torch.autograd.grad(compressed, dosage)[0], torch.autograd.grad(direct, dosage)[0])


def test_only_head_updates_and_checkpoint_round_trips(tmp_path, monkeypatch):
    torch.manual_seed(73)
    monkeypatch.setattr(gain, "PRETRAIN", 0)
    monkeypatch.setattr(gain, "STEPS", 4)
    monkeypatch.setattr(gain, "CACHE_MICROBATCH", 4)
    base = SharedReceiveWaveform("one_way")
    with torch.no_grad():
        base.direction.out.weight.normal_(std=.05)
    iq = torch.randn((20, 256), dtype=torch.complex64)
    signal = iq + .05
    data = {"clean": iq, "signal": signal, "observed": torch.stack((signal + .1, signal - .1), dim=1)}
    reports = {}
    for mode in gain.MODES:
        root = tmp_path / mode
        reports[mode] = gain.fit(mode, base, data, data, root, device="cpu")
        model = gain.WithdrawableGain(mode)
        model.load_state_dict(torch.load(root / "model.pt", weights_only=True))
        for name, value in model.base.state_dict().items():
            torch.testing.assert_close(value, base.state_dict()[name], rtol=0, atol=0)
        estimate, dose, _ = model.readout(iq[:2])
        assert torch.isfinite(estimate).all()
        assert ((dose >= gain.MIN_DOSE[mode]) & (dose <= gain.MAX_DOSE)).all()
        assert model.head[-1].weight.abs().max() > 0
        last = json.loads((root / "losses.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        assert last["loss_by_view"]["identity"]["mean_losses"]["clean"] > 0
    assert reports["bounded"]["view_exposures"] == reports["withdraw"]["view_exposures"]
    assert reports["bounded"]["trainable_parameters"] == reports["withdraw"]["trainable_parameters"]
