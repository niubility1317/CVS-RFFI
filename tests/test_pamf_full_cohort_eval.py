import unittest

import numpy as np

from experiments.pamf_advisor_supplements import full_cohort


class OriginalPredictionsTest(unittest.TestCase):
    def setUp(self):
        self.ids = np.array(['packet-1', 'packet-2'])
        self.meta = {
            'status': 'ALL_PREDICTIONS_COMPLETE',
            'run_id': full_cohort.PAPER,
            'row_id': full_cohort.original_row(2026092701),
            'truth_read': False,
            'query_fit': False,
            'views': list(full_cohort.VIEWS),
            'readouts': ['raw', 'DURA-L', 'DURA-LU'],
        }
        self.pred = {'ids': self.ids}
        for view in full_cohort.VIEWS:
            self.pred['raw__' + view] = np.array([0, 1], dtype=np.int64)
            self.pred['DURA-LU__' + view] = np.array([1, 0], dtype=np.int64)

    def test_valid_matching_previous_decisions_are_reused(self):
        result = full_cohort.validate_previous(self.meta, self.pred, self.ids, 2026092701)
        np.testing.assert_array_equal(result['raw__clean'], [0, 1])
        np.testing.assert_array_equal(result['DURA-LU__clean'], [1, 0])

    def test_different_physical_order_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'physical IDs'):
            full_cohort.validate_previous(self.meta, self.pred, self.ids[::-1], 2026092701)

    def test_wrong_seed_and_incomplete_prediction_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'identity'):
            full_cohort.validate_previous(self.meta, self.pred, self.ids, 2026092702)
        self.meta['status'] = 'PARTIAL'
        with self.assertRaisesRegex(ValueError, 'identity'):
            full_cohort.validate_previous(self.meta, self.pred, self.ids, 2026092701)

    def test_missing_view_and_invalid_decisions_are_rejected(self):
        del self.pred['raw__practical_low_urban']
        with self.assertRaisesRegex(ValueError, 'prediction'):
            full_cohort.validate_previous(self.meta, self.pred, self.ids, 2026092701)
        self.pred['raw__practical_low_urban'] = np.array([0, 6])
        with self.assertRaisesRegex(ValueError, 'prediction'):
            full_cohort.validate_previous(self.meta, self.pred, self.ids, 2026092701)

    def test_predictor_config_rejects_nested_truth(self):
        with self.assertRaisesRegex(ValueError, 'truth'):
            full_cohort.reject_truth({'tests': {'cross_rx': {'truth': 'hidden.json'}}})

    def test_capacity_counts_other_owners_and_pending_workers(self):
        gpus = [(3, 'gpu3', 12000), (4, 'gpu4', 20000), (6, 'gpu6', 8000)]
        processes = [('gpu3', 10), ('gpu4', 20), ('gpu4', 21)]
        self.assertEqual(full_cohort.eligible_gpus(gpus, processes, {}, [3, 4, 6], 9000), [3])
        self.assertEqual(full_cohort.eligible_gpus(gpus, processes, {3: 99}, [3, 4, 6], 9000), [])


if __name__ == '__main__':
    unittest.main()
