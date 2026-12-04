import unittest

import numpy as np

from experiments.pamf_advisor_supplements import channel_realizations as c


class ChannelSamplingTest(unittest.TestCase):
    def test_sample_is_fixed_across_channel_realizations(self):
        first = c.locked_indices(10000, 'cross_rx')
        second = c.locked_indices(10000, 'cross_rx')
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(first), 3072)
        self.assertEqual(len(np.unique(first)), 3072)

    def test_rejects_unknown_or_insufficient_population(self):
        with self.assertRaises(ValueError):
            c.locked_indices(10000, 'source')
        with self.assertRaises(ValueError):
            c.locked_indices(100, 'cross_rx')

    def test_scorer_configuration_rejects_model_inputs(self):
        with self.assertRaises(ValueError):
            c.validate_score({'source_output':'checkpoint'})


if __name__ == '__main__':
    unittest.main()
