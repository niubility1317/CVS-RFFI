import unittest
from unittest.mock import patch

import torch
from torch import nn

import twc_multipath as q
import twc_multipath_run as run
from sfx5_mobile import size


class TestMultipath(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(344)

    def test_echo_and_valid_tail(self):
        for n in (256,8192):
            x = torch.randn(3,n,dtype=torch.complex64)
            observed = x+(.15+.12j)*q.delay(x,6)
            valid = torch.ones_like(x.real)
            valid[:,-24:] = 0
            residual,adjoint,corr = q.echo_features(x,observed,valid)
            self.assertLess(residual.norm(),.12*((observed-x)*valid).norm())
            changed = observed.clone()
            changed[:,-24:] += 100.
            for a,b in zip((residual,adjoint,corr),q.echo_features(x,changed,valid),strict=True):
                torch.testing.assert_close(a,b)
            for z in q.echo_features(x,x,valid):
                torch.testing.assert_close(z,torch.zeros_like(x))
            for z in q.echo_features(0*x,x,valid):
                self.assertTrue(z.isfinite().all())

    def test_replay_and_update(self):
        def fake(reader,out,side):
            return out.real[:,:8],out.imag[:,:16]
        x = torch.randn(52,256,dtype=torch.complex64)
        tree = None
        for key in ("MPA0","MPA4","MPA7","MPA11"):
            net = q.MultipathStudent(key).eval()
            early,late = q.groups(net)
            self.assertLess(size(net)["real_scalars"],1000000)
            self.assertEqual(sum(p.numel() for p in early+late)+65*128,397296)
            signature = [(k,p.shape) for k,p in net.state_dict().items()]
            self.assertEqual(signature,tree or signature)
            tree = signature
            y,logit = net.observe(x)
            targets = dict(y=x,initial=y,logit=logit,final=.9*x,observation=x,z=x,
                           edits=torch.randn(52,2,256,dtype=x.dtype)*.01,features=torch.randn(52,16,128),
                           clean_scores=torch.randn(52,8),teacher_scores=torch.randn(52,8),
                           teacher_feature=torch.randn(52,16))
            aux = nn.Linear(64,128)
            with patch.object(q.previous.b,"forward",side_effect=fake):
                loss,metrics = q.objective(net,key,aux,targets,None,lambda a:a,"wisig",1.)
            self.assertTrue(metrics.isfinite().all())
            loss.backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in early+late))
            self.assertTrue(all(p.grad is None for p in net.base.base.parameters()))
            with torch.no_grad():
                net.read.weight.normal_(std=.003)
                for n in (256,8192):
                    batch = torch.randn(2,n,dtype=torch.complex64)
                    z = net(batch)
                    self.assertTrue(z.isfinite().all())
                    torch.testing.assert_close(z[:1],net(batch[:1]),atol=.001,rtol=.001)

    def test_roles_and_dependencies(self):
        from predict import modes
        tasks = run.tasks()
        self.assertEqual(len(tasks),76)
        done = set()
        for name,mode,args,deps,_ in tasks:
            self.assertTrue(set(deps)<=done)
            if mode=="fit":
                self.assertIn("prepare-source",deps[0])
            if mode=="score" and args[-1]!="pairs":
                self.assertIn("predict-",deps[0])
                self.assertEqual(modes(args[-1]),["raw","restored"])
            done.add(name)
        info = dict(**run.signature("lora","MPA9"),**size(q.MultipathStudent("MPA9")))
        run.validate("lora","MPA9",info)
        for bad in (dict(parent_key="PWC10"),dict(parent="unknown"),dict(side="wisig"),
                    dict(U_label_reads=1),dict(target_reads=1),dict(real_scalars=1000001)):
            with self.assertRaises(ValueError):
                run.validate("lora","MPA9",dict(info,**bad))
