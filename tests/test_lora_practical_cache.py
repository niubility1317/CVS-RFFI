import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_lora_main import full_packet_views, lora_practical_cache as cache


def test_prepared_lora_views_match_the_serial_channel_in_packet_order(tmp_path, monkeypatch):
    receivers = ('b200_2',)
    views = ('clean', 'practical_high', 'practical_low_urban')
    count = 4
    for module in (cache, full_packet_views):
        monkeypatch.setattr(module, 'TARGET', receivers)
        monkeypatch.setattr(module, 'LIMIT', count)
    monkeypatch.setattr(cache, 'VIEWS', views)
    target = tmp_path / 'tx_blind'
    target.mkdir()
    contract = dict(protocol=full_packet_views.PROTOCOL, receivers=list(receivers), per_receiver=count,
                    TX_truth_read=False, input_fs=full_packet_views.NATIVE_RATE)
    (target / 'contract.json').write_text(json.dumps(contract), encoding='utf-8')
    rng = np.random.default_rng(29)
    shape = (count, cache.PACKET_LEN)
    packets = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
    np.save(target / 'b200_2_packets.npy', packets, allow_pickle=False)
    simulator = Path(__file__).resolve().parents[1] / 'code'

    folder = tmp_path / 'practical'
    cache.prepare(target, simulator, folder, workers=2)
    cache.check(folder, target, simulator)
    assert not (folder / 'b200_2' / 'clean.npy').exists()
    for view in views[1:]:
        expected = np.stack([cache.channel_job(view, 'b200_2', item) for item in enumerate(packets)])
        actual = cache.load_view(folder, 'b200_2', view)
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    with pytest.raises(ValueError, match='registered LoRa'):
        cache.check(folder, tmp_path / 'other_target', simulator)
