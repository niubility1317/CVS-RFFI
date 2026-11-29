import numpy as np
import pytest

from experiments.pamf_lora_main.shared_jointfailure_formal import validate_matrix, exposure_mask


def test_frozen_matrix_requires_all_views_and_valid_five_readouts():
    matrix = {view: np.zeros((5, 4), dtype=np.int16) for view in ('clean', 'urban')}
    validate_matrix(matrix, ('clean', 'urban'), count=4, classes=10)
    with pytest.raises(ValueError):
        validate_matrix({'clean': matrix['clean']}, ('clean', 'urban'), count=4, classes=10)
    matrix['urban'][0, 0] = 10
    with pytest.raises(ValueError):
        validate_matrix(matrix, ('clean', 'urban'), count=4, classes=10)


def test_exposure_mask_excludes_exact_predeclared_physical_ids():
    ids = np.asarray(['a', 'b', 'c'])
    assert exposure_mask(ids, {'b', 'z'}).tolist() == [True, False, True]


def test_formal_worker_keeps_joint_candidate_scope_during_prediction(monkeypatch):
    from experiments.pamf_lora_main import shared_jointfailure_formal as formal
    from experiments.pamf_lora_main import shared_jointfailure_run as candidate
    from experiments.pamf_lora_main import shared_fullfusion_target as target
    before = target.candidate
    def fake_worker(runtime, dataset):
        assert target.candidate is candidate
        assert candidate.TRAIN_REAL and candidate.NATIVE_LORA_GAIN
        return dataset
    monkeypatch.setattr(formal, '_worker', fake_worker)
    assert formal.worker('unused', 'lora') == 'lora'
    assert target.candidate is before


def test_formal_control_names_match_dataset_checkpoint_contract():
    from experiments.pamf_lora_main.shared_jointfailure_formal import modes_for
    assert modes_for('lora')[3] == 'lora_r69_adapt'
    assert modes_for('wisig')[3] == 'dura_v1'
