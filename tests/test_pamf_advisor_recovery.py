import json
from pathlib import Path
import tempfile
import unittest

from experiments.pamf_advisor_supplements import recovery


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.row = 'budget630-ssl-s2026092702'

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')

    def test_completed_score_is_reused_without_training_or_prediction(self):
        self.put(f'readouts/{self.row}/predictions/complete.json',
                 {'status': 'ALL_PREDICTIONS_COMPLETE', 'run_id': recovery.PARENT_RUN,
                  'row_id': self.row, 'truth_read': False, 'query_fit': False})
        self.put(f'readouts/{self.row}/scores/complete.json',
                 {'status': 'SCORED_COMPLETE', 'run_id': recovery.PARENT_RUN, 'row_id': self.row})
        self.put(f'readouts/{self.row}/scores/scores.json',
                 {'run_id': recovery.PARENT_RUN, 'row_id': self.row, 'truth_last': True,
                  'target_feedback_forbidden': True, 'model_seed': 2026092702})
        self.assertEqual(recovery.inspect_previous(self.root, self.row, 2026092702), 'SCORED')

    def test_completed_source_is_reused_for_prediction(self):
        self.put(f'F/{self.row}/source/complete.json',
                 {'status': 'SOURCE_FROZEN', 'epoch': 50, 'updates': 11100,
                  'target_access': False, 'U_truth_read': False,
                  'config': {'run_id': recovery.PARENT_RUN, 'row_id': self.row,
                             'model_seed': 2026092702}})
        self.assertEqual(recovery.inspect_previous(self.root, self.row, 2026092702), 'predict')

    def test_foreign_seed_checkpoint_is_rejected(self):
        self.put(f'F/{self.row}/source/complete.json',
                 {'status': 'SOURCE_FROZEN', 'epoch': 50, 'updates': 11100,
                  'target_access': False, 'U_truth_read': False,
                  'config': {'run_id': recovery.PARENT_RUN, 'row_id': self.row,
                             'model_seed': 2026092703}})
        with self.assertRaises(ValueError):
            recovery.inspect_previous(self.root, self.row, 2026092702)

    def test_training_needs_more_headroom_than_prediction(self):
        self.assertEqual(recovery.pick_action(['train', 'predict'], free_mib=9000), 'predict')
        self.assertIsNone(recovery.pick_action(['train'], free_mib=12000))
        self.assertEqual(recovery.pick_action(['train'], free_mib=16000), 'train')

    def test_adaptive_complete_score_reuses_original_row(self):
        from experiments.pamf_advisor_supplements import adaptive_recovery
        row = 'budget630-adaptive-s2026092702'
        self.put(f'readouts/{row}/predictions/complete.json',
                 {'status': 'ALL_PREDICTIONS_COMPLETE', 'run_id': adaptive_recovery.OLD_RUN,
                  'row_id': row, 'truth_read': False, 'query_fit': False})
        self.put(f'readouts/{row}/scores/complete.json',
                 {'status': 'SCORED_COMPLETE', 'run_id': adaptive_recovery.OLD_RUN, 'row_id': row})
        self.put(f'readouts/{row}/scores/scores.json',
                 {'run_id': adaptive_recovery.OLD_RUN, 'row_id': row, 'truth_last': True,
                  'target_feedback_forbidden': True, 'model_seed': 2026092702})
        self.assertTrue(adaptive_recovery.scored(self.root, row, 2026092702))
        with self.assertRaises(ValueError):
            adaptive_recovery.scored(self.root, row, 2026092703)


if __name__ == '__main__':
    unittest.main()
