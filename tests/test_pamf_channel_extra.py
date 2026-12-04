import unittest

from experiments.pamf_advisor_supplements import channel_extra_realizations as extra


class ExtraChannelDispatchTest(unittest.TestCase):
    def test_two_foreign_processes_allow_one_worker_when_memory_suffices(self):
        gpus = [(6, 'gpu6', 23000), (3, 'gpu3', 14000)]
        processes = [('gpu6', 1), ('gpu6', 2), ('gpu3', 3), ('gpu3', 4)]
        self.assertEqual(extra.eligible(gpus, processes, {}, [6, 3], 9000), [6, 3])
        self.assertEqual(extra.eligible(gpus, processes, {6: 5}, [6, 3], 9000), [3])

    def test_deduplicates_pids_and_respects_process_and_memory_limits(self):
        gpus = [(6, 'gpu6', 23000), (3, 'gpu3', 8999)]
        processes = [('gpu6', 1), ('gpu6', 1), ('gpu6', 2)]
        self.assertEqual(extra.eligible(gpus, processes, {}, [6, 3], 9000), [6])
        processes.append(('gpu6', 3))
        self.assertEqual(extra.eligible(gpus, processes, {}, [6, 3], 9000), [])

    def test_channel_seeds_do_not_overlap_the_registered_pair(self):
        self.assertEqual(extra.SEEDS, (2026120404, 2026120405))
        self.assertTrue(set(extra.SEEDS).isdisjoint({2026120402, 2026120403}))


if __name__ == '__main__':
    unittest.main()
