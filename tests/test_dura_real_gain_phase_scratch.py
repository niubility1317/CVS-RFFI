import pytest
import torch

from experiments.pamf_lora_main.dura_real_gain_phase_scratch import PhaseScratchGain


@pytest.mark.parametrize('length', [256, 8192])
def test_gain_preserves_anchor_phase_and_is_bounded(length):
    torch.manual_seed(42)
    gain = PhaseScratchGain()
    with torch.no_grad():
        gain.net[-1].weight.normal_(0., 0.2)
        gain.net[-1].bias.fill_(0.1)
    received = torch.randn(2, length, dtype=torch.complex64)
    anchor = torch.randn(2, length, dtype=torch.complex64)
    physical = torch.randn(2, length, dtype=torch.complex64, requires_grad=True)
    restored, scale = gain(received, anchor, physical)
    ratio = torch.fft.fft(restored, norm='ortho') / torch.fft.fft(anchor, norm='ortho')
    assert torch.allclose(ratio.imag, torch.zeros_like(ratio.imag), atol=2e-4)
    assert torch.allclose(ratio.real, scale, atol=2e-4)
    assert bool(((scale >= .75) & (scale <= 1.25)).all())
    restored.abs().square().mean().backward()
    assert physical.grad is not None and torch.isfinite(physical.grad).all()
    assert physical.grad.abs().sum() > 0


def test_gain_rejects_mismatched_packet_contract():
    with pytest.raises(ValueError):
        PhaseScratchGain()(torch.randn(2, 256, dtype=torch.complex64),
                           torch.randn(2, 128, dtype=torch.complex64),
                           torch.randn(2, 256, dtype=torch.complex64))


def test_phase_model_context_restores_original_classes_on_failure():
    from experiments.pamf_lora_main import dura_real_gain_scratch as scratch
    from experiments.pamf_lora_main.dura_real_gain_phase_scratch import (
        LoRaPhaseScratchFusion, WiSigPhaseScratchFusion, phase_models,
    )
    original = scratch.LoRaScratchFusion, scratch.WiSigScratchFusion
    with pytest.raises(RuntimeError), phase_models():
        assert (scratch.LoRaScratchFusion, scratch.WiSigScratchFusion) == (
            LoRaPhaseScratchFusion, WiSigPhaseScratchFusion,
        )
        raise RuntimeError('simulate failure')
    assert (scratch.LoRaScratchFusion, scratch.WiSigScratchFusion) == original


def test_prediction_rejects_unverified_or_wrong_source_proof():
    from experiments.pamf_lora_main.dura_real_gain_phase_scratch_formal import (
        RULE, validate_phase_proof,
    )
    from experiments.pamf_lora_main.dura_real_gain_phase_scratch_source import SEEDS
    proof = dict(status='SOURCE_FROZEN', dataset='wisig', seed=SEEDS['wisig'],
                 updates=18000, phase_steps=6000, V_reads=0, target_reads=0,
                 joint_branch_teacher_weight=.5, F_reads=0, TX_reads=0, pseudo_labels=0,
                 source_views=['practical_high', 'practical_mid', 'practical_low_suburban',
                               'practical_high_urban', 'practical_mid_urban', 'practical_low_urban'],
                 teacher_policy='source_preselected_r17', fusion_rule=RULE)
    validate_phase_proof(proof, 'wisig')
    for key, value in [('target_reads', 1), ('F_reads', 1), ('TX_reads', 1),
                       ('teacher_policy', 'unverified'), ('fusion_rule', 'ordinary_mix')]:
        bad = dict(proof, **{key: value})
        with pytest.raises(ValueError):
            validate_phase_proof(bad, 'wisig')
