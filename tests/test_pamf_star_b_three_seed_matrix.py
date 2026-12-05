import unittest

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


if __name__ == '__main__':
    unittest.main()
