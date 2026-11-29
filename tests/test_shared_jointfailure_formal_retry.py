import numpy as np
import pytest

from experiments.pamf_lora_main.shared_jointfailure_formal_retry import threaded_views, validate_reusable_clean


def test_threaded_channel_preserves_physical_order_and_values():
    raw = np.arange(12, dtype=np.float32).reshape(6, 2)
    def channel(view, receiver, pair):
        index, packet = pair
        return packet + index
    result = threaded_views(channel, 'urban', 'rx', raw, workers=2)
    expected = np.stack([channel('urban', 'rx', pair) for pair in enumerate(raw)])
    np.testing.assert_array_equal(result, expected)


def test_reusable_clean_requires_frozen_valid_readout_and_log_marker(tmp_path):
    data = np.zeros((5, 2000), dtype=np.int16)
    path = tmp_path/'clean.npy'
    np.save(path, data)
    log = tmp_path/'lora-worker.log'
    log.write_text('JOINT_FORMAL_PREDICTED lora b200_2 clean 2000\n', encoding='utf-8')
    np.testing.assert_array_equal(validate_reusable_clean(path, log), data)
    log.write_text('incomplete\n', encoding='utf-8')
    with pytest.raises(ValueError):
        validate_reusable_clean(path, log)


def test_wisig_reuse_waits_until_writer_exits_and_complete_marker_is_valid(tmp_path):
    import json
    from experiments.pamf_lora_main.shared_jointfailure_formal_retry import ready_previous_wisig
    from experiments.pamf_lora_main import shared_jointfailure_formal as core
    marker = tmp_path/'complete.json'
    marker.write_text('{', encoding='utf-8')
    assert not ready_previous_wisig(marker, alive=True)
    with pytest.raises(ValueError):
        ready_previous_wisig(marker, alive=False)
    marker.write_text(json.dumps(dict(status='PREDICTIONS_FROZEN', splits=core.SPLITS,
        views=list(core.VIEWS), modes=list(core.modes_for('wisig')), truth_read=False,
        candidate=core.PARENT)), encoding='utf-8')
    assert ready_previous_wisig(marker, alive=False)
