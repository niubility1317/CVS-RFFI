import unittest
import torch
import edge_completion as q


class BoundaryTests(unittest.TestCase):
    def test_suffix_reconstruction_and_phase(self):
        torch.manual_seed(114)
        data = torch.randn(1200,256,dtype=torch.complex64)
        data[:,-24:] = data[:,:24]-.3j*data[:,200:224]
        m = q.Recovery("ECP0",256)
        m.map_tail.copy_(q.ridge(data))
        x = torch.randn(8,256,dtype=torch.complex64)
        z = m.extend(x)
        torch.testing.assert_close(z[:,:232],x[:,24:])
        self.assertLess(float((z[:,232:]-(x[:,24:48]-.3j*x[:,224:248])).abs().mean()),.03)
        torch.testing.assert_close(m.extend(1j*x),1j*z)
        with self.assertRaises(ValueError):
            q.ridge(data[:,:240])

    def test_missing_region_has_no_measurement_penalty(self):
        x = torch.randn(4,256,dtype=torch.complex64)
        t = torch.tensor([2,2,2,2])
        a = q.base.delay(x,-24)
        a[:,-24:] = 77
        self.assertLess(q.support_penalty(a,x,x,t).item(),1.e-8)
        self.assertGreater(q.support_penalty(a,x,x,t-1).item(),.1)

    def test_shared_fit_and_readout(self):
        for n in (256,8192):
            x = torch.randn(4,n,dtype=torch.complex64)
            s = x+.1*torch.randn_like(x)
            y = s+.05*torch.randn_like(x)
            kind = torch.tensor([2,0,2,0])
            def read(z):
                return z.real[:,:6],z.real[:,2:12]
            torch.manual_seed(13)
            base = q.base.Recovery("XEQ3",n)
            for k in q.KEYS:
                torch.manual_seed(13)
                m=q.Recovery(k,n)
                if m.complete:
                    m.map_tail.normal_(std=.05)
                else:
                    torch.testing.assert_close(base(y),m(y))
                loss,t = q.objective(m,y,s,x,kind,read,1.)
                loss.backward()
                self.assertEqual(len(t),len(q.FIELDS)-1)
                self.assertTrue(all(p.grad.isfinite().all() for p in m.parameters()))
                torch.testing.assert_close(m(y)[:1],m(y[:1]),atol=.001,rtol=.001)


if __name__=="__main__":
    unittest.main()
