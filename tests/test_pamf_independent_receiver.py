import io
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.pamf_advisor_supplements import independent_receiver as run


class IndependentReceiverProtocolTest(unittest.TestCase):
    def test_heldout_receiver_must_be_disjoint_from_all_source_receivers(self):
        run.check_source_contract({'classes': list(run.CLASSES), 'source_rxs': [1, 3, 4, 6, 8]})
        with self.assertRaises(ValueError):
            run.check_source_contract({'classes': list(run.CLASSES), 'source_rxs': [1, 3, 4, 6, 24]})
        with self.assertRaises(ValueError):
            run.check_source_contract({'classes': list(reversed(run.CLASSES)), 'source_rxs': [1, 3, 4, 6, 8]})

    def test_raw_pickle_rejects_unexpected_global_classes(self):
        with self.assertRaises(pickle.UnpicklingError):
            run.NumpyOnly(io.BytesIO(pickle.dumps(Path))).load()

    def test_normalization_is_per_packet_and_rejects_zero_energy(self):
        rng = np.random.default_rng(123)
        raw = rng.normal(size=(3, 256, 2)).astype(np.float64)
        result = run.normalize_packets(raw)
        expected = np.asarray(raw[0], dtype=np.float32).T
        expected /= np.sqrt(np.mean(expected[0] ** 2 + expected[1] ** 2) + 1e-12)
        np.testing.assert_allclose(result[0], expected, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.mean(np.sum(result ** 2, axis=1), axis=1), 1, rtol=1e-6)
        with self.assertRaises(ValueError):
            run.normalize_packets(np.zeros((1, 256, 2), dtype=np.float64))

    def test_truth_is_opened_only_after_all_routes_and_views_are_complete(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run.write_json(root / 'complete.json', {'status': 'PARTIAL'})
            with self.assertRaisesRegex(ValueError, 'predictions'):
                run.score({'prediction_output': str(root), 'truth_path': str(root / 'missing-truth.npz'),
                           'output_root': str(root / 'scores')})

    def test_prediction_configuration_rejects_truth(self):
        with self.assertRaises(ValueError):
            run.reject_predictor_truth({'public_data': '/tmp/public', 'truth': '/tmp/truth'})

    def test_gpu_capacity_counts_other_users_and_preserves_memory_headroom(self):
        gpus = [(1, 'gpu1', 11525), (3, 'gpu3', 9999)]
        processes = [('gpu1', 10), ('gpu1', 11), ('gpu1', 12), ('gpu1', 12)]
        self.assertEqual(run.eligible_gpus(gpus, processes, [1, 3], 10000), [1])
        processes.append(('gpu1', 13))
        self.assertEqual(run.eligible_gpus(gpus, processes, [1, 3], 10000), [])

    def test_smoke_config_is_preserved_when_smoke_result_is_written(self):
        root = Path('/tmp/example')
        self.assertNotEqual(run.config_path(root, 'smoke'), root / 'smoke.json')

    def test_star_is_frozen_for_the_project_state_integrity_check(self):
        import torch
        from experiments.pamf_channel_pl.restored_source import snapshot, unchanged
        source = torch.nn.Linear(2, 6)
        target = run.freeze_star(torch.nn.Linear(2, 6), source.state_dict())
        before = snapshot(target)
        with torch.inference_mode():
            target(torch.ones(2, 2))
        self.assertTrue(unchanged(target, before))


if __name__ == '__main__':
    unittest.main()
