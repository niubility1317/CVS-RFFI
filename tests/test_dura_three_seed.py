import unittest

from experiments.pamf_advisor_supplements import dura_three_seed as run


class DuraThreeSeedProtocolTest(unittest.TestCase):
    def test_fixed_restorer_and_two_missing_classifier_seeds(self):
        jobs = run.rows()
        self.assertEqual(len(jobs), 10)
        self.assertEqual({job['model_seed'] for job in jobs}, {2026092702, 2026092703})
        self.assertEqual(sum(job['kind'] == 'stress' for job in jobs), 2)
        self.assertEqual(sum(job['kind'] == 'channel' for job in jobs), 8)

    def test_predictions_reject_truth(self):
        with self.assertRaises(ValueError):
            run.check_prediction({'target_truth': '/private'})


if __name__ == '__main__':
    unittest.main()
