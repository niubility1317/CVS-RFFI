import unittest
from unittest.mock import patch

import torch
from torch import nn
import rca5_bridge as q
import rca5_bridge_run as run


class BridgeTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(442)

    def test_input_authority_and_queue(self):
        plan = run.tasks()
        self.assertEqual(len(set(t[0] for t in plan)),108)
        self.assertTrue(all(f.is_relative_to(run.ROOT) for t in plan for f in t[-1]))
        self.assertEqual(sum("fit-source" in t[0] for t in plan),32)
        for key in q.KEYS:
            for side in ("wisig","lora"):
                meta = dict(**run.signature(side,key),parameters=run.PARAMETERS[q.CONFIG[key][0]])
                run.validate(side,key,meta)
                for bad in (dict(side="other"),dict(parent_key="TWC3"),dict(U_label_reads=1),
                            dict(target_reads=1),dict(f_updated=True),dict(steps=2400)):
                    with self.assertRaises(ValueError):
                        run.validate(side,key,dict(meta,**bad))
        with self.assertRaises(ValueError):
            run.signature("wisig","RCA5")

    def test_cut_and_training(self):
        def proxy(reader,x,side):
            return x.real[:,:8],x.imag[:,:16]
        teacher = q.build("RCA5","ECA3",256).eval().requires_grad_(False)
        y = torch.randn(6,256,dtype=torch.complex64)
        d = {k:torch.randn_like(y) for k in ("base","cp","cycle","tc","edited","nre","precursor","final")}
        d.update(y=y,logits=torch.randn(6,3),features=torch.randn(6,16,128),
                 clean_scores=torch.randn(6,8),teacher_scores=torch.randn(6,8),
                 teacher_feature=torch.randn(6,16))
        for key in ("BRG0","BRG4","BRG8","BRG11"):
            net = q.Bridge(key,256,teacher)
            self.assertEqual(run.size(net)["parameters"],run.PARAMETERS[net.cut])
            self.assertEqual(net.sensor is None,net.cut!="nre")
            self.assertEqual(net.edit is None,net.cut in ("cycle","tc"))
            self.assertEqual(hasattr(net.prior,"wave"),net.cut!="cycle")
            self.assertNotIn("heads",net.state_dict())
            aux = nn.Linear(64,128)
            with patch.object(q.b,"forward",side_effect=proxy):
                loss,log = q.objective(net,q.CONFIG[key][1],aux,d,None,lambda x:x,"wisig",1.)
            loss.backward()
            self.assertTrue(log.isfinite().all())
            self.assertEqual(len(log)+1,len(q.NAMES))
            for name,p in net.named_parameters():
                if name.startswith(("trunk.","output.")):
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(p.grad.isfinite().all())
                else:
                    self.assertIsNone(p.grad)
            self.assertGreater(net.output.weight.grad.norm(),0.)
        self.assertFalse(any(p.grad is not None for p in teacher.parameters()))

    def test_runner_reservations(self):
        with patch.object(run.bank,"gpu_choices",side_effect=[[1],[],[1],[1]]), \
                patch.object(run.time,"monotonic",side_effect=[0,7,20,51]):
            gate = run.Capacity()
            self.assertEqual([gate(run.tasks()[0],{}) for _ in range(4)],[[],[],[],[1]])
