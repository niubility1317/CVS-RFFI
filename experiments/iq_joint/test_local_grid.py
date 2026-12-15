import unittest
import torch
from local_grid import ARMS, make, spec, criterion
from calibration import evidence, patch_stats, combine
from iq_inverse import power
from panel import SCREEN_ARMS
from predict import modes


class GridTests(unittest.TestCase):
    def test_all_widths_and_targets(self):
        torch.set_num_threads(2)
        torch.manual_seed(129)
        self.assertEqual(len(set(map(spec,ARMS))),12)
        for n in (256,8192):
            t,z,a,b,y,s = torch.randn(6,3,n,dtype=torch.complex64)
            y[0]=s[0]
            for key in ARMS:
                self.assertIn(key,SCREEN_ARMS)
                self.assertEqual(modes(key),["raw","restored"])
                width,free,soft = spec(key)
                def energy(v):
                    return power(v.reshape(3,-1,width)).mean(-1)
                model = make(key)
                with torch.no_grad():
                    model.layers[-1].weight.normal_(std=.03)
                coeff = model(evidence(y,z-a-b,a,b,width))
                if not free:
                    self.assertTrue(all(not c.imag.any() for c in coeff))
                actual = criterion(key,coeff,patch_stats(t,z,a,b,y,s,width))
                change = combine(z,a,b,coeff,width)-z
                r,noise = energy(t-z),energy(y-s)
                gain = noise/(r+noise+1e-6) if soft else (noise>0).float()
                diff = change - gain.repeat_interleave(width,dim=1)*(t-z)
                expected = ((energy(diff)+.05*energy(change))/(r.mean(1,True)+1e-4)).mean()
                torch.testing.assert_close(actual,expected)
                actual.backward()
                self.assertTrue(all(p.grad.isfinite().all() for p in model.parameters()))
