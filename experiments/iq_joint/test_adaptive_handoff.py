import unittest
from unittest.mock import patch

import btl1_adaptive_run as task
import rx_run


class HandoffTest(unittest.TestCase):
    def test_calibration_uses_physical_wisig(self):
        def check(side):
            self.assertEqual(task.b.PARENT,task.b.RUNS/rx_run.RUN)
            raise LookupError("physical reader first")
        with patch.object(task.prior.bank.bank.r.bank,"ids_for",side_effect=check):
            with self.assertRaisesRegex(LookupError,"physical reader first"):
                next(task.source_batches("wisig"))

    def test_copy_only_a_completed_group(self):
        for state in (dict(running={"lora-fit-G0":1},done=[]),dict(running={},done=[]),
                      dict(running={},done=["lora-fit-G0","lora-predict-G0"])):
            with patch.object(task.b,"read",return_value=state),self.assertRaises(ValueError):
                task.completed_lora(0)
        cap = task.Capacity()
        self.assertEqual(cap(task.tasks()[1],{}),[None])
        self.assertNotEqual(task.ROOT,task.ORIGINAL)
