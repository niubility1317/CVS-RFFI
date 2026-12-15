import unittest
from unittest.mock import patch
import numpy as np
from action_seeds_run import run, first, ARMS, SEEDS, RUN
from predict import modes
from panel import SCREEN_ARMS


class Draws(unittest.TestCase):
    def test_exclude_completed_and_wrong_draws(self):
        for name in ("AF6A","AF7A","AF8","AF0D","AFBA","AF3"):
            with self.assertRaises(ValueError):
                run("train","wisig",name)
        self.assertEqual(len(set(ARMS)),22)
        with patch.object(first,"run") as runner:
            for a in ARMS:
                run("predict","lora",a)
                runner.assert_called_with("predict","lora",a[:-1],seed=SEEDS[a[-1]],row=a,run_id=RUN)
                self.assertIn(a,SCREEN_ARMS)
                self.assertEqual(len(modes(a)),4 if int(a[2])>=6 else 2)

    def test_coverage_for_new_draws(self):
        for side,n,nl,half in [("wisig",62700,6300,48),("lora",27700,2800,8)]:
            for draw in "BC":
                sampler=first.TwoVisits(np.arange(n)^1,nl,side,True,extra=1,seed=SEEDS[draw])
                for _ in range(first.STEPS[side]):
                    sampler.plan(half)
                sampler.validate_coverage(sampler.coverage())
