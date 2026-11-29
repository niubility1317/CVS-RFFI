import json
import numpy as np
import pytest

from experiments.pamf_lora_main.shared_jointfailure_formal_score import require_all_frozen, validate_local


def test_truth_gate_rejects_missing_or_partial_prediction_state(tmp_path):
    with pytest.raises(ValueError):
        require_all_frozen(tmp_path)


def test_truth_gate_requires_every_dataset_view_and_exact_mode_contract(tmp_path, monkeypatch):
    from experiments.pamf_lora_main import shared_jointfailure_formal as formal
    from experiments.pamf_lora_main import w24_native_full
    monkeypatch.setattr(w24_native_full, 'TARGET', ('rx0',))
    monkeypatch.setattr(formal, 'LORA_N', 3)
    monkeypatch.setattr(formal, 'SPLITS', {'cross_rx': 2, 'cross_both': 1})
    (tmp_path/'state.json').write_text(json.dumps({'status':'ALL_FORMAL_PREDICTIONS_FROZEN',
        'target_truth_read':False}), encoding='utf-8')
    lora = tmp_path/'lora'; lora.mkdir(); (lora/'rx0').mkdir()
    (lora/'complete.json').write_text(json.dumps(dict(status='PREDICTIONS_FROZEN', receivers=['rx0'],
        views=list(formal.VIEWS), modes=list(formal.modes_for('lora')), truth_read=False,
        candidate=formal.PARENT)), encoding='utf-8')
    wisig = tmp_path/'wisig'; wisig.mkdir()
    (wisig/'complete.json').write_text(json.dumps(dict(status='PREDICTIONS_FROZEN', splits=formal.SPLITS,
        views=list(formal.VIEWS), modes=list(formal.modes_for('wisig')), truth_read=False,
        candidate=formal.PARENT)), encoding='utf-8')
    for view in formal.VIEWS:
        np.save(lora/'rx0'/(view+'.npy'), np.zeros((5,3), dtype=np.int16))
    for split, ids in (('cross_rx', ['a','b']), ('cross_both', ['c'])):
        folder = wisig/split; folder.mkdir()
        np.save(folder/'ids.npy', np.asarray(ids))
        for view in formal.VIEWS:
            np.save(folder/(view+'.npy'), np.zeros((5,len(ids)), dtype=np.int16))
    validate_local(tmp_path)
    (wisig/'cross_rx'/'practical_low_urban.npy').unlink()
    with pytest.raises(FileNotFoundError):
        validate_local(tmp_path)
    (tmp_path/'state.json').write_text(json.dumps({'status':'TARGET_PREDICTING','target_truth_read':False}), encoding='utf-8')
    with pytest.raises(ValueError):
        require_all_frozen(tmp_path)
