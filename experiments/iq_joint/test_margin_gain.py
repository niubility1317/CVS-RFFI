import unittest
import torch
import margin_gain as q


class MarginTest(unittest.TestCase):
    def test_directional_derivatives_and_guard(self):
        torch.manual_seed(110)
        data = q.components(*(torch.randn(5,256,dtype=torch.complex64) for _ in range(4)))
        ref = torch.tensor([[7.,-2.]]).repeat(5,1)
        def scores(z):
            a = z[:,1].real+2*z[:,3].imag
            return torch.stack((a,-a),1)
        result = q.observations(data,ref,scores)
        expected = 2*(data[1][:,:,1].real+2*data[1][:,:,3].imag)
        torch.testing.assert_close(result[:,q.WIDTH:-2],expected)
        plain = q.observations(data,ref,scores,plain=True)
        self.assertTrue((plain[:,-1]==0).all())
        net = q.MarginGain(q.KEYS[7],torch.nn.Identity(),256)
        net.coeff.normal_()
        z = net.correct(data)
        torch.testing.assert_close(z[:1],net.correct(tuple(x[:1] for x in data)))
        self.assertTrue((q.rms(z-data[0])<=.01501*q.rms(data[0])).all())

    def test_pair_geometry_and_clean_stability(self):
        a = torch.randn(1,3900,q.WIDTH+8)
        a[:,:,-2]=1.
        a[:,1800:3600] = a[:,:1800]
        torch.testing.assert_close(q.solve(a,q.PLANS[7]),q.solve(a,q.PLANS[6]))
        with self.assertRaises(ValueError):
            q.solve(a[:,:3600],q.PLANS[7])
        a[0,0,1]=float("nan")
        with self.assertRaises(ValueError):
            q.solve(a,q.PLANS[7])


if __name__=="__main__":
    unittest.main()
