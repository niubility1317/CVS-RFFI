import unittest
from pathlib import Path
import sys
from types import SimpleNamespace

from experiments.pamf_advisor_supplements import three_seed_matrix as run


class ThreeSeedMatrixProtocolTest(unittest.TestCase):
    def test_all_advisor_settings_have_two_missing_seeds_per_method(self):
        rows = run.rows()
        self.assertEqual(len(rows), 144)
        self.assertEqual(len({r['row_id'] for r in rows}), 144)
        settings = {r['setting'] for r in rows}
        self.assertEqual(len(settings), 24)
        for setting in settings:
            group = [r for r in rows if r['setting'] == setting]
            self.assertEqual({(r['method'], r['model_seed']) for r in group},
                             {(method, seed) for method in ('ssl', 'pl', 'star_b') for seed in run.NEW_SEEDS})
        previous = run.existing_rows()
        self.assertEqual(len(previous), 72)
        self.assertTrue(all(r['model_seed'] == run.ORIGINAL_SEED for r in previous))
        self.assertEqual(len({r['row_id'] for r in rows + previous}), 216)

    def test_prediction_forbids_truth_and_unregistered_model(self):
        with self.assertRaises(ValueError):
            run.check_prediction({'method': 'ssl', 'truth': 'private'})
        with self.assertRaises(ValueError):
            run.check_prediction({'method': 'unknown'})

    def test_all_required_scenarios_are_registered(self):
        self.assertEqual(run.VIEWS[-3:], ('leo_clear_weak', 'leo_low_elev_weak', 'leo_rain_weak'))
        self.assertEqual(len(run.VIEWS), 10)

    def test_weak_channel_matches_project_implementation(self):
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
        from cvsrffi.eval import apply_sat_channel_for_scenario
        x = torch.linspace(-1., 1., 2 * 2 * 256).reshape(2, 2, 256)
        for name in run.WEAK:
            a = run.weak_channel(x, name, torch.Generator().manual_seed(123))
            b, _ = apply_sat_channel_for_scenario(x, name, SimpleNamespace(), gen=torch.Generator().manual_seed(123))
            torch.testing.assert_close(a, b, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
