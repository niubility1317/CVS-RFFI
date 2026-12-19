import unittest
import torch
import raw_return as m
import raw_return_run as r


class ReturnTests(unittest.TestCase):
    def test_literal_iq_and_complementary_details(self):
        a=torch.randn(4,256,dtype=torch.complex64)
        y=.4*a+.1*torch.randn_like(a)
        waves=m.candidates(y,a)
        self.assertTrue(torch.equal(waves[:,0],y))
        torch.testing.assert_close(waves[:1],m.candidates(y[:1],a[:1]))
        for i in (2,4):
            torch.testing.assert_close(waves[:,i]+waves[:,i+1],2*waves[:,1])
        scores=torch.zeros(5,4,6,4)
        scores[:,:,:,2]=1.
        scores[:,:,0,0]=.04
        scores[:,:,3,0]=.05
        self.assertTrue(torch.equal(m.choose("RWR0",a,waves,scores)[0],y))
        self.assertTrue(torch.equal(m.choose("RWR1",a,waves,scores)[0],waves[:,3]))
        scores[0,:,:,0]=-.001
        self.assertTrue(torch.equal(m.choose("RWR3",a,waves,scores)[0],a))
        scores[:,:,:,3]=1.
        for k in m.ARMS:
            self.assertTrue(torch.equal(m.choose(k,a,waves,scores)[0],a))
        with self.assertRaises(ValueError):
            m.first("PDV4")

    def test_shared_filter_and_noise_pairs(self):
        h=torch.arange(10)
        x=torch.randn(10,256,dtype=torch.complex64)
        noise=torch.randn_like(x)*.02
        torch.testing.assert_close(r.response(x+noise,h)-r.response(x,h),r.response(noise,h))
        torch.testing.assert_close(r.response(x,h)[2:3],r.response(x[2:3],h[2:3]))
        ids=h.repeat_interleave(37)
        code=torch.arange(37).repeat(10)
        gamma=r.rotation(ids,code).reshape(10,37)
        self.assertEqual(int(gamma.sum()),185)
        self.assertTrue(torch.equal(gamma[:,:18],gamma[:,18:36]))
        self.assertEqual(gamma[:,:18].sum(1).tolist(),[9]*10)

    def test_disputed_reference(self):
        t=torch.zeros(1,6,4)
        t[0,:,0]=torch.tensor([1,1,0,0,2,2])
        z=t.clone()
        z[0,:,0]=torch.tensor([1,0,1,2,0,1])
        self.assertEqual(r.consensus(t,z)[0,:,0].tolist(),[1,0,0,2,2,2])
        torch.testing.assert_close(r.consensus(t,t),t)
        self.assertTrue(torch.equal(r.consensus(t,z),r.consensus(z,t)))
