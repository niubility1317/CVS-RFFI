import tempfile
import unittest
from pathlib import Path

from experiments.pamf_advisor_supplements import heldout_star_b as run


class HeldoutStarBProtocolTest(unittest.TestCase):
    def test_paper_b_recipe_and_seed_are_required(self):
        resolved = {'model_seed': 2026092702, 'variant': 'cross-rx-label-anchor',
                    'checkpoint_init': 'scratch',
                    'recipe': {'cross_rx_identity_weight': .20, 'labeled_ce_floor': .30}}
        run.check_star_b(resolved, 2026092702)
        for patch in ({'variant': 'other'}, {'model_seed': 2026092701},
                      {'recipe': {'cross_rx_identity_weight': 0., 'labeled_ce_floor': .30}}):
            with self.assertRaises(ValueError):
                run.check_star_b(dict(resolved, **patch), 2026092702)

    def test_scorer_waits_for_all_seed_predictions_before_opening_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'predictions'):
                run.score_all({'run_root': tmp, 'truth_path': str(Path(tmp) / 'missing')})

    def test_predictor_rejects_truth_configuration(self):
        with self.assertRaises(ValueError):
            run.check_prediction_config({'model_seed': 2026092701, 'target_truth': '/private'})
        with self.assertRaises(ValueError):
            run.check_prediction_config({'model_seed': 42})


if __name__ == '__main__':
    unittest.main()
