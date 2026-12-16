import unittest
import numpy as np
import replay_student_run as r
from panel import SCREEN_ARMS
from predict import modes


class LongReplayTests(unittest.TestCase):
    def test_exact_coverage_of_all_new_realizations(self):
        for side,n,nl,half in (("wisig",62700,6300,48),("lora",27700,2800,8)):
            counts=[]
            for kind in r.STRATEGIES:
                sim=r.Replay(np.arange(n)^1,nl,side,r.st.SEED,None,kind,
                             levels=np.arange(n)//2%3,extra=1)
                for _ in range(r.STEPS[side]):
                    sim.choose(half)
                cov=sim.coverage()
                r.check_exposure(kind,cov)
                for group in cov.values():
                    self.assertEqual(group["new_unique"],group["packets"]*(6 if kind=="fresh" else 0))
                counts.append(cov)
            for key in ("L","U"):
                self.assertEqual(counts[1][key]["scenes"],counts[2][key]["scenes"])
                self.assertEqual(counts[0][key]["clean"],counts[2][key]["clean"])
            with self.assertRaises(ValueError):
                r.check_exposure("fresh",counts[1])

    def test_study_axes(self):
        for i,key in enumerate(r.ARMS):
            self.assertEqual(r.strategy(key),("uniform","replay","fresh","fresh")[i//2])
            self.assertEqual(r.base_method(key) in r.st.HARD,i>=6)
            self.assertEqual(r.st.hyper(r.base_method(key)),8e-6 if i%2 else 2e-6)
            self.assertEqual(len(modes(key)),4)
            self.assertIn(key,SCREEN_ARMS)
        with self.assertRaises(ValueError):
            r.run("train","lora","ST2")
