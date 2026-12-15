import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from observable_seeds_run import ARMS, recipe, first, SEEDS
from predict import modes


class Continuations(unittest.TestCase):
    def test_legal_recipes_only(self):
        for side,key in [("wisig","O7"),("wisig","O0A"),("lora","O8C"),("other","O7B")]:
            with self.assertRaises(ValueError):
                recipe(side,key,False)

    def test_paired_arms_keep_loss_and_loader(self):
        with patch.object(first,"recipe") as build:
            for arm in ARMS:
                build.return_value = SimpleNamespace(init_net=lambda k,f:k,loss=lambda n,k,x:k)
                cfg=recipe("wisig",arm,True)
                build.assert_called_with("wisig",arm[:2],True,seed=SEEDS[arm[-1]])
                self.assertEqual((cfg.init_net(arm,None),cfg.loss(None,arm,None)),(arm[:2],arm[:2]))
                self.assertEqual(modes(arm),["raw","restored"])

    def test_source_orders_differ_and_cover_every_packet(self):
        for side,n,nl,half in [("wisig",62700,6300,48),("lora",27700,2800,8)]:
            starts=[]
            for seed in (first.SEED,*SEEDS.values()):
                sampler=first.TwoVisits(np.arange(n)^1,nl,side,True,extra=1,seed=seed)
                starts.append(tuple(sampler.plan(half)[0].ravel()))
                for _ in range(first.STEPS[side]-1):
                    sampler.plan(half)
                sampler.validate_coverage(sampler.coverage())
            self.assertEqual(len(set(starts)),3)
