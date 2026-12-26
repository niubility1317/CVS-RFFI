import unittest
import torch
from torch import nn
import frame_phase as q


class Tests(unittest.TestCase):
    def test_onset_and_padding(self):
        torch.set_num_threads(2)
        torch.manual_seed(99)
        for n in (256,8192):
            x = torch.randn(4,n,dtype=torch.complex64)
            u = x/q.rms(x)
            delayed = q.delay(1.2j*x,24)
            self.assertLess(float(q.rms(q.innovation(delayed,u)).max()),1.e-4)
            self.assertLess(float(q.rms(q.innovation(x,u)).max()),1.e-4)
            model = q.Recovery("SFP3",nn.Identity(),n)
            with torch.no_grad():
                for frame in model.frames:
                    frame.readout[-1].bias.normal_()
                z=model.correct(delayed,x)
                torch.testing.assert_close(z[:1],model.correct(delayed[:1],x[:1]),atol=.001,rtol=.001)
            with self.assertRaises(ValueError):
                model(x.real)

    def test_source_rotation_direction(self):
        for n in (256,8192):
            x = torch.randn(5,n,dtype=torch.complex64)
            a = x*torch.exp(2j*torch.pi*torch.arange(n)*.75/n)
            read = lambda z: z[:,:6].real
            def loss(k):
                return q.objective(k,a,x,a,read(x),read(a),read,a,2)[1]
            corrected,control=loss("SFP1"),loss("SFP2")
            torch.testing.assert_close(q.wave_error(a,x).mean(),control[1])
            self.assertLess(float(corrected[1]),.001)
            self.assertGreater(float(control[1]),1.)
            torch.testing.assert_close(corrected[2:],control[2:])
            with self.assertRaises(ValueError):
                loss('bad')


if __name__=="__main__":
    unittest.main()
