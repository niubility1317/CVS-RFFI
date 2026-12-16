import unittest
import torch
from torch import nn
import numpy as np
import packet_metric_run as task
from packet_metric import MetricInverse, expand_system, fit
from predict import modes
from panel import SCREEN_ARMS


class PacketMetricTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(64)

    def test_exact_system_embedding(self):
        w=torch.randn(9,3).softmax(1)
        x=torch.randn(9,3,6)
        y=torch.randn(9,6,1)
        h,b=expand_system(x@x.mT,(x@y).squeeze(-1),w)
        full=(x[:,None]*w[:,:,None,None]).reshape(9,9,6)
        torch.testing.assert_close(h,(full@full.mT).sum(0))
        torch.testing.assert_close(b,(full@y).sum(0).flatten())

    def test_frozen_metric_and_analytic_solver(self):
        network=nn.Linear(32,6).eval().requires_grad_(False)
        def read(z):
            h=torch.view_as_real(z[:,:16]).flatten(1)
            return network(h),h
        a=torch.randn(30,256,dtype=torch.complex64)
        x=.25*torch.randn(30,3,256,dtype=torch.complex64)
        target=a+.5*x[:,0]-.2*x[:,1]
        w=torch.randn(30,3).softmax(1)
        for key in task.ARMS:
            self.assertIn(key,SCREEN_ARMS)
            self.assertEqual(modes(key),["raw","restored"])
            model=MetricInverse(key,256,tuple(nn.Identity() for _ in range(4)))
            batches=[(a,x,w,target,torch.arange(30))]
            rows=fit(model,batches,read,read(target),42)
            self.assertEqual(len(rows),3 if model.use_teacher else 1)
            z=model.apply_coef(a,model.design(x),w@model.coef)
            self.assertLess((z-target).abs().mean(),.1*(a-target).abs().mean())
            self.assertTrue(all(v.grad is None for v in network.parameters()))
            self.assertTrue(model.coef.isfinite().all())

    def test_native_graph_and_independent_packets(self):
        with torch.no_grad():
            model=MetricInverse("PM3",256).eval()
            model.coef.normal_(std=.1)
            model.cycle.basis.copy_(torch.randn_like(model.cycle.basis)/16)
            model.modes.basis.copy_(model.cycle.basis)
            x=torch.randn(2,256,dtype=torch.complex64)
            graph=torch.jit.freeze(torch.jit.trace(model,x[:1],check_trace=False))
            torch.testing.assert_close(graph(x[1:]),model(x)[1:],atol=2e-5,rtol=1e-4)

    def test_source_only(self):
        for nL,n in [(6300,62700),(2800,27700)]:
            ids=task.subset(nL,n)
            self.assertEqual(len(np.unique(ids)),1024)
            self.assertEqual(int((ids<nL).sum()),256)
            self.assertLess(int(ids.max()),n)
        for side in ("lora","wisig"):
            p=task.contract(side,"PM3")
            self.assertEqual(len(p["parent"]),4)
            self.assertTrue(all("/"+side+"/" in s for s in p["parent"]))
            self.assertFalse(p["f_updated"])
        with self.assertRaises(ValueError):
            task.run("score","lora","PM3")
        with self.assertRaises(ValueError):
            task.contract("wisig","CC3")
