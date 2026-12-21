import unittest
import torch
import pdv_shared as m
from predict import modes


class TestShared(unittest.TestCase):
    def test_separate_direction_products(self):
        for n in (256, 8192):
            dsp = m.av.Analysis(n)
            if n == 8192:
                torch.manual_seed(23)
                dsp.matrix.normal_(std=.02)
                dsp.crop.random_(0, n)
                dsp.edges.random_(0, n)
                dsp.grid.copy_(torch.arange(432)/384000)
                dsp.inv.fill_(1)
                dsp.den.fill_(1)
            x = torch.randn(2, n, dtype=torch.complex64, requires_grad=True)
            out = dsp(x)
            fields = [torch.randn_like(out) for _ in range(6)]
            original = [torch.autograd.grad(out, x, f, retain_graph=True)[0] for f in fields]
            merged = m.project_all(dsp, x, fields)
            for a, b in zip(original, merged, strict=True):
                torch.testing.assert_close(a, b, atol=1.e-5, rtol=1.e-4)

    def test_same_spectrum_features(self):
        torch.manual_seed(128)
        source = m.cb.Proposals(256).eval().requires_grad_(False)
        shared = m.SharedSpectrum(source).eval()
        self.assertEqual(source.state_dict().keys(), shared.state_dict().keys())
        x = torch.randn(2, 256, dtype=torch.complex64)
        with torch.no_grad():
            for a,b in zip(source(x), shared(x), strict=True):
                torch.testing.assert_close(a,b)

    def test_roles(self):
        for key in m.ORIGIN:
            self.assertEqual(modes(key), ["raw", "restored"])
        for key, side in (("LCD3", "wisig"), ("LCS3", "wrong")):
            with self.assertRaises(ValueError):
                m.optimized(key, side)
