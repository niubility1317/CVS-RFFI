from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_forward_cg as cg


class ForwardCGTests(TestCase):
    def setUp(self):
        torch.manual_seed(311)
        torch.set_num_threads(2)

    def test_complex_adjoint_at_nonperiodic_edges(self):
        for n in (256, 8192):
            x, y = torch.randn(2, 3, n, dtype=torch.complex128)
            taps = torch.randn(3, n, cg.TAPS, dtype=x.dtype)*.15
            lhs = (cg.forward_map(x, taps).conj()*y).sum(-1)
            rhs = (x.conj()*cg.adjoint(y, taps)).sum(-1)
            torch.testing.assert_close(lhs, rhs, atol=1.e-10, rtol=1.e-10)

    def test_quadratic_energy_and_dense_solution(self):
        n = 27
        x, z = torch.randn(2, 1, n, dtype=torch.complex128)
        h = torch.randn(1, n, cg.TAPS, dtype=x.dtype)*.06
        identity = torch.eye(n, dtype=x.dtype)
        mat = cg.forward_map(identity, h).T
        expected = torch.linalg.solve(mat.mH@mat+cg.RIDGE*identity, mat.mH@x.T+cg.RIDGE*z.T)
        result = cg.solve(x, h, z, 24)
        torch.testing.assert_close(result, expected.T, atol=1.e-6, rtol=1.e-6)
        def risk(u):
            return ((cg.forward_map(u,h)-x).abs().square()+cg.RIDGE*(u-z).abs().square()).mean()
        self.assertLess(risk(cg.solve(x,h,z,3)),risk(cg.solve(x,h,z,1)))
        torch.testing.assert_close(cg.solve(x, torch.zeros_like(h), x, 3), x)

    def test_recompute_and_gradient(self):
        for n in (256, 8192):
            x = torch.randn(3,n,dtype=torch.complex64)
            z = x+.08*torch.randn_like(x)
            y = z+.12*torch.randn_like(z)
            for mode in cg.VARIANTS:
                model = cg.Inverse(mode)
                value = cg.loss(model,y,z,x)
                value.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
                for branch in (model.channel, model.noise):
                    self.assertGreater(sum(float(p.grad.abs().sum()) for p in branch.parameters()),0)
                with torch.no_grad():
                    masks = torch.tensor([True,True,False])
                    w, u = model.interventions(y,masks)
                    torch.testing.assert_close(u[:,0],u[:,2]+u[:,3])
                    torch.testing.assert_close(w[-1],y[-1].expand(6,n))
                    alt = model.channel(y)
                    only = cg.solve(y,alt,model.center(y),1 if mode=='one' else 3)
                    torch.testing.assert_close(only[:2],w[:2,1])
                    for k in (4,5):
                        torch.testing.assert_close(cg.direct.r.rms(u[:,0]),cg.direct.r.rms(u[:,k]))
