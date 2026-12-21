import unittest
from unittest.mock import patch

import torch
from torch import nn

import twc_cycle_modes as q
import twc_cycle_modes_run as run
from sfx5_mobile import size


class TestCycleModes(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(617)

    def test_covariance_and_partial_cycle(self):
        for n in (256,8192):
            frame = q.CycleBasis(n)
            raw = torch.randn(64,n,dtype=torch.complex64)
            energy = torch.linspace(1.,.02,64)
            retained = frame.fit(raw,energy)
            self.assertTrue(0<retained<1.)
            identity = torch.eye(64,dtype=raw.dtype)
            basis = frame.synthesis(identity)
            torch.testing.assert_close(frame.analysis(basis),identity,rtol=.0001,atol=.0001)
            x = torch.randn(3,2,n,dtype=raw.dtype)
            torch.testing.assert_close(frame.analysis(x),x@basis.mH,atol=.0001,rtol=.0001)
            original = raw*energy.sqrt()[:,None]
            compressed = basis*frame.energy.sqrt()[:,None]
            self.assertAlmostEqual(retained,float(compressed.norm().square()/original.norm().square()),4)
            with self.assertRaises(ValueError):
                frame.fit(raw,-energy)

    def test_geometry_and_gradients(self):
        def fake(reader,out,side):
            return out.real[:,:8],out.imag[:,:16]
        tree = None
        for k,n in (("CSM0",256),("CSM4",256),("CSM8",256),("CSM11",8192)):
            net = q.ModalStudent(k,n)
            shapes = [(name,p.shape) for name,p in net.named_parameters()]
            self.assertEqual(shapes,tree or shapes)
            tree = shapes
            net.frame.fit(torch.randn(64,n,dtype=torch.complex64)/n**.5,torch.ones(64))
            side = "wisig" if n==256 else "lora"
            run.validate(side,k,{**run.signature(side,k),**size(net)})
            x = torch.randn(3,n,dtype=torch.complex64)
            net.eval()
            initial,logit = net.observe(x)
            with torch.no_grad():
                net.read.weight.normal_(std=.003)
                torch.testing.assert_close(net(x)[:1],net(x[:1]),atol=.001,rtol=.001)
            early,late = q.groups(net)
            batch = dict(y=x,initial=initial,logit=logit,final=.9*x,observation=x,z=x,
                     edits=torch.randn(3,2,n,dtype=x.dtype)*.01,features=torch.randn(3,16,128),
                     clean_scores=torch.randn(3,8),teacher_scores=torch.randn(3,8),
                     teacher_feature=torch.randn(3,16),paired_iq=x)
            with patch.object(q.mp.previous.b,"forward",side_effect=fake):
                loss,log = q.objective(net,k,nn.Linear(64,128),batch,None,lambda a:a,side,.5)
            self.assertEqual(len(log)+1,len(q.NAMES))
            loss.backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in early+late))
            self.assertGreater(net.modal.read[-1].weight.grad.norm(),0)
            self.assertTrue(all(p.grad is None for p in net.base.base.parameters()))

    def test_paired_order_and_roles(self):
        from predict import modes
        for ix,pack in run.prev.bank.batches(torch.Generator().manual_seed(32)):
            torch.testing.assert_close(pack[:48],ix[:48].remainder(1800)//6)
            torch.testing.assert_close(pack[-4:]+3600,ix[-4:])
        info = dict(**run.signature("lora","CSM11"),**size(q.ModalStudent("CSM11",8192)))
        for issue in (dict(parent_key="MPA9"),dict(side="wisig"),dict(real_scalars=1000000),
                      dict(target_reads=1),dict(U_label_reads=1),dict(f_updated=True)):
            with self.assertRaises(ValueError):
                run.validate("lora","CSM11",dict(info,**issue))
        self.assertEqual(len(run.tasks()),76)
        for name,mode,args,deps,_ in run.tasks():
            if mode=="score" and args[-1]!="pairs":
                self.assertIn("predict-",deps[0])
                self.assertEqual(modes(args[-1]),["raw","restored"])
