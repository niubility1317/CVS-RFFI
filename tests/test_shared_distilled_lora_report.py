import pytest

from experiments.pamf_lora_main import shared_distilled_lora_report as lora
from experiments.pamf_lora_main import shared_jointfailure_report as common


def test_single_dataset_remains_explicit_and_proof_checked(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='Both independently scored'):
        common.render({'lora': {}}, tmp_path)
    proof = dict(status='SOURCE_FROZEN', dataset='lora', seed=lora.SEED, steps=lora.STEPS, batch=2,
                 source_u_exposures=lora.STEPS*2, architecture='ScratchRelaxedDuraRealGain',
                 restoration_teacher='LoRa native real gain', initialization='random_restorer_no_restoration_checkpoint',
                 TX_reads=0, V_reads=0, target_reads=0, pseudo_accepted=1, margin_accepted=1,
                 seconds=1, peak_cuda_bytes=1, parameters=1)
    captured = {}
    monkeypatch.setattr(lora.report, 'render', lambda scores, output, **kw: captured.update(scores=scores, **kw))
    lora.render({'status': 'ANALYZED'}, proof, tmp_path)
    assert set(captured['scores']) == {'lora'} and captured['allow_lora_only'] is True
    assert captured['candidate'] == lora.RUN
    assert 'CHECKPOINT_PROVENANCE_UNVERIFIED' in '\n'.join(captured['method_lines'])
    proof['restoration_teacher'] = 'other'
    with pytest.raises(ValueError, match='mismatched LoRa'):
        lora.render({}, proof, tmp_path)
