"""Frozen-checkpoint and observation-path checks for scratch formal tests."""
import pytest
import torch

from experiments.pamf_lora_main.dura_real_gain_scratch_formal import (
    restore_lora, validate_training_proof,
)


def proof(dataset):
    common = dict(status='SOURCE_FROZEN', dataset=dataset, updates=3000, V_reads=0, target_reads=0)
    if dataset == 'lora':
        return dict(common, seed=2026114761, U_truth_reads=0, exact_action_reads=0, F_frozen=True)
    return dict(common, seed=2026114777, F_reads=0, TX_reads=0, pseudo_labels=0)


@pytest.mark.parametrize('dataset', ['lora', 'wisig'])
def test_reject_incomplete_or_unlawful_source_checkpoint(dataset):
    good = proof(dataset)
    validate_training_proof(good, dataset)
    for key in ('status', 'updates', 'seed', 'V_reads', 'target_reads'):
        bad = dict(good)
        bad[key] = 'bad'
        with pytest.raises(ValueError):
            validate_training_proof(bad, dataset)
    bad = dict(good)
    bad['U_truth_reads' if dataset == 'lora' else 'F_reads'] = 1
    with pytest.raises(ValueError):
        validate_training_proof(bad, dataset)


def test_lora_formal_uses_training_packet_scale():
    class RecordingIdentity(torch.nn.Module):
        def forward(self, value):
            torch.testing.assert_close(value.abs().square().mean(-1), torch.ones(len(value)))
            return value
    raw = torch.randn(2, 8192, dtype=torch.complex64) * 3
    torch.testing.assert_close(restore_lora(RecordingIdentity(), raw), raw)
