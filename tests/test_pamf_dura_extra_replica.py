import unittest

from experiments.pamf_advisor_supplements import f0_dura_extra as extra


class ExtraRestorerReplicaTest(unittest.TestCase):
    def test_extra_seed_is_distinct_and_single(self):
        self.assertEqual(extra.G_SEEDS, (2026092704,))
        self.assertTrue(set(extra.G_SEEDS).isdisjoint({2026092702, 2026092703}))

    def test_gpu_capacity_counts_foreign_and_pending_pids(self):
        gpus = [(6, 'gpu6', 23000), (3, 'gpu3', 11999)]
        processes = [('gpu6', 10), ('gpu6', 10), ('gpu6', 11)]
        self.assertEqual(extra.eligible(gpus, processes, {}, [6, 3], 12000), [6])
        self.assertEqual(extra.eligible(gpus, processes, {6: 12}, [6, 3], 12000), [])
        processes.append(('gpu6', 12))
        self.assertEqual(extra.eligible(gpus, processes, {}, [6, 3], 12000), [])


if __name__ == '__main__':
    unittest.main()
