import unittest
import torch
from torch import nn
import svd_front as q


class Tests(unittest.TestCase):
    def test_excess_and_inference(self):
        torch.manual_seed(37)
        torch.set_num_threads(2)
        for n in (256,8192):
            y = torch.randn(4,n,dtype=torch.complex64)
            signal = y+.08*torch.randn_like(y)
            cal = q.Calibrator()
            design = q.design(y,signal)
            with torch.enable_grad():
                value,parts = q.objective(cal,*design)
                self.assertTrue((parts>=0).all())
                value.backward()
                for group in (cal.power,cal.gain):
                    self.assertGreater(nn.utils.clip_grad_norm_(group.parameters(),1.,error_if_nonfinite=True),0)
            models = {k:q.Recovery(k,nn.Identity(),n,cal) for k in q.KEYS}
            batch = q.grouped(models,y)
            with torch.no_grad():
                for i,k in enumerate(q.KEYS):
                    z = torch.cat([models[k](x[None]) for x in y])
                    torch.testing.assert_close(z,batch[k],atol=.001,rtol=.001)
                    if i>=2:
                        torch.testing.assert_close(z,.5*(batch[q.KEYS[i-2]]+y),atol=.001,rtol=.001)
                with self.assertRaises(ValueError):
                    models[k](y.real)
                with self.assertRaises(ValueError):
                    models[k](y[:,:-1])
                with self.assertRaises(ValueError):
                    q.design(y,signal[:-1])

    def test_spectrum(self):
        val = torch.arange(1.,8.)[None]
        torch.testing.assert_close(q.optimal(val,torch.zeros(1,1),1.),torch.ones_like(val))
        keep = q.optimal(val,torch.ones(1,1),1.)
        torch.testing.assert_close(keep,(1.-4./val).clamp_min(0.).sqrt())
        with self.assertRaises(ValueError):
            q.Recovery("SNG3",nn.Identity(),256)


if __name__=="__main__":
    unittest.main()
