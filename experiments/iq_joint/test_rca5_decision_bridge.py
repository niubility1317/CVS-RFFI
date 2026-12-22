import unittest
from unittest.mock import patch
import torch
from torch import nn

import rca5_decision_bridge_run as r


class TestDecisionBridge(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(471)
        torch.set_num_threads(2)

    def test_frozen_identity(self):
        for k in r.q.KEYS:
            spec = r.signature("wisig",k)
            meta = dict(**spec,parameters=10497364 if spec["family"]<2 else 9860324)
            r.validate("wisig",k,meta)
            for err in (dict(side="lora"),dict(parent_key="BRG0"),dict(steps=1),
                        dict(U_label_reads=1),dict(target_reads=1),dict(family=-1),dict(recipe=[])):
                with self.assertRaises(ValueError):
                    r.validate("wisig",k,dict(meta,**err))

    def test_one_fit_three_predictions(self):
        jobs = r.tasks()
        self.assertEqual(len(set(j[0] for j in jobs)),92)
        for s in r.b.SIDES:
            for g in range(4):
                name = s+"-fit-G"+str(g)
                self.assertEqual(len(next(j for j in jobs if j[0]==name)[4]),3)
                self.assertEqual([j[2][-1] for j in jobs if j[3]==[name]],list(r.keys(g)))
                self.assertEqual([r.q.CONFIG[k][2] for k in r.keys(g)],[.35,.7,1.])
                for k in r.keys(g):
                    score = next(j for j in jobs if j[0]==s+"-score-"+k)
                    self.assertEqual(score[3],[s+"-predict-"+k])
        with patch.object(r.base,"source",return_value={"teacher":"RCA5","ids":torch.arange(8)}), \
                patch.object(torch,"load",return_value={"side":"lora","shard":0,"teacher":"RCA5","ids":torch.arange(8)}):
            with self.assertRaises(ValueError):
                r.source("wisig",0,None)

    def test_edit_gradient(self):
        data = {s:torch.randn(6,256,dtype=torch.complex64) for s in
                ("y","risk","nre","edited","base","cp")}
        data["features"] = torch.randn(6,16,128)
        data["logits"] = torch.randn(6,3)
        data["risk"][0] = data["nre"][0]
        for key in ("BPD0","BPD11"):
            net = r.q.DecisionBridge(key,256)
            loss,log = r.q.objective(net,r.q.CONFIG[key][1],nn.Linear(64,128),data)
            loss.backward()
            self.assertTrue(log.isfinite().all())
            self.assertAlmostEqual(float(log[-1]),5/6,places=6)
            self.assertGreater(net.output.weight.grad.norm(),0.)
            self.assertFalse(any(p.requires_grad for p in net.decision.parameters()))
            self.assertFalse(any(p.requires_grad for p in net.proj.parameters()))
