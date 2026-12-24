import unittest
import torch
from torch import nn
import repeat_risk as q
import repeat_risk_run as trial


class RepeatedRiskTests(unittest.TestCase):
    def test_preserve_measured_noise_energy_and_keep_original_first(self):
        x = torch.randn(5,256,dtype=torch.complex64)
        y = x+.2*torch.randn_like(x)
        draws = trial.matched_draws(y,x,torch.Generator().manual_seed(19))
        torch.testing.assert_close(draws[0],y)
        torch.testing.assert_close(draws[-1],x)
        torch.testing.assert_close(q.rms(draws[:-1]-x),q.rms(y-x).expand(8,-1,-1))
        self.assertFalse(torch.equal(draws[1],draws[2]))
        result = torch.ones(9,3,dtype=torch.long)
        result[0,0] = result[7,0] = result[-1,0] = 0
        result[:8,2] = torch.arange(8)%2+1
        self.assertEqual(trial.hit_bits(result,torch.zeros(3,dtype=torch.long)).tolist(),
                         [[129,1,0],[0,0,1],[0,0,0]])
        with self.assertRaises(ValueError):
            trial.hit_bits(result[:-1],torch.zeros(3))

    def test_reverse_twins_and_no_fluctuation_for_constant_targets(self):
        torch.manual_seed(19)
        obs = torch.randn(3900,q.COUNT+2)
        obs[:,-1] = 1
        obs[1800:3600,-2] = obs[:1800,-2]
        obs[3600:,-2] = 0
        m = q.moments(obs)
        self.assertEqual(m[2,:-1,-1].abs().max().item(),0)
        swap = torch.cat((obs[1800:3600],obs[:1800],obs[3600:]))
        torch.testing.assert_close(m,q.moments(swap))
        obs[1800,-1] = 2
        with self.assertRaises(ValueError):
            q.moments(obs)

    def test_linearized_complex_edit_and_bound(self):
        torch.manual_seed(10)
        for n in (256,8192):
            y = torch.randn(3,n,dtype=torch.complex64)
            data = q.describe(tuple(y+.1*torch.randn_like(y) for _ in range(5)))
            z = data[0]
            expected = torch.tensor([9.,0.]).repeat(3,1)
            def reader(t):
                return t.real[:,:2]
            design = q.design(data,expected,reader,False)
            m = q.Recovery("NRV3",nn.Identity(),n)
            coeff = torch.randn(q.SHAPE)*.01
            def margin(t):
                m.coeff.copy_(t*coeff)
                a,b = reader(m.apply_edit(data)).unbind(1)
                return a-b
            torch.testing.assert_close((margin(.01)-margin(-.01))/.02,design[:,:-2]@coeff.flatten(),
                                       atol=.00005,rtol=.001)
            m.coeff.normal_(std=8)
            out = m.apply_edit(data)
            self.assertTrue((q.rms(out-z)<=.04001*q.rms(z)).all())
            torch.testing.assert_close(m.apply_edit(tuple(t[:1] for t in data)),out[:1])
            with self.assertRaises(ValueError):
                m(y.real)

    def test_same_draws_cannot_supply_fluctuation_information(self):
        obs = torch.zeros(3900,q.COUNT+2)
        obs[:,-1]=1.
        obs[:3600,0]=1.
        obs[:3600,-2]=.5
        theta = q.solve(q.moments(obs),3900)
        torch.testing.assert_close(theta['NRV0'],theta['NRV1'])
        torch.testing.assert_close(theta['NRV3'],theta['NRV1'])
        self.assertGreater(float(theta['NRV1'].abs().max()),.25)
        with self.assertRaises(ValueError):
            trial.signature('other','NRV1')


if __name__=="__main__":
    unittest.main()
