import unittest
import torch
import native_pair as m
import native_pair_run as r


class NativePairTests(unittest.TestCase):
    def test_native_timing_and_separate_gradients(self):
        torch.manual_seed(24)
        net=m.Editor()
        y=torch.randn(4,256,dtype=torch.complex64)
        a=m.delay(y,-24)+.12*torch.randn_like(y)
        waves,simple,aux,*_=net(y,a)
        torch.testing.assert_close(waves[:,0],y,atol=0,rtol=0)
        torch.testing.assert_close(waves[:,1],y,atol=0,rtol=0)
        torch.testing.assert_close(waves[:,2],a,atol=0,rtol=0)
        (simple.sum()+aux.sum()).backward()
        for p in [net.received,net.restored]:
            self.assertFalse(any(v.grad is not None for v in p.parameters()))
        with torch.no_grad():
            net.received.tap.weight.normal_(std=.08)
            net.restored.mix[-1].weight.normal_(std=.08)
        whole=net(y,a)
        one=net(y[:1],a[:1])
        for u,v in zip(whole,one,strict=True):
            torch.testing.assert_close(u[:1],v,rtol=.001,atol=1.e-5)
        self.assertTrue(torch.equal(whole[0][:,0],y))
        self.assertFalse(torch.equal(whole[0][:,1],y))
        self.assertFalse(torch.equal(whole[0][:,2],a))

    def test_literal_retention_and_risk(self):
        scores=torch.tensor([[[.4,.2,-.2],[.3,.1,.2],[-.2,-.2,.1]],
                             [[-.1,-.1,.1],[-.3,.3,-.1],[.5,.4,-.1]]])
        a=torch.randn(2,256,dtype=torch.complex64)
        waves=torch.randn(2,3,256,dtype=torch.complex64)
        expected=[[2,2],[3,3],[1,0],[2,3],[1,3],[2,3],[1,3],[2,0]]
        for i,k in enumerate(m.group("NPR40")):
            out,idx=m.choose(k,a,waves,scores)
            self.assertEqual(idx[:,0].long().tolist(),expected[i])
            for j,d in enumerate(expected[i]):
                self.assertTrue(torch.equal(out[j],a[j] if not d else waves[j,d-1]))
        with self.assertRaises(ValueError):
            m.select('RFD1',scores)

    def test_sign_preserving_rewards(self):
        prior=torch.tensor([[8.,0.,-1.],[0.,6.,-1.]])
        teacher=torch.tensor([[0.,6.,-1.],[0.,6.,-1.]])
        waves=torch.stack((prior.flip(0),prior,teacher),1)
        g,h,_,_,_=r.route_labels(prior,waves,teacher,torch.tensor([.01,.9]))
        self.assertTrue(g[0,0]>0 and g[1,0]<0)
        self.assertEqual(h.tolist(),[[1.,0.,1.],[-1.,0.,0.]])
        self.assertTrue(torch.equal(g[:,1],torch.zeros(2)))

    def test_contracts_and_coordinates(self):
        x=torch.randn(4,256,dtype=torch.complex64)
        y=m.delay(x,24)
        disparity=m.aligned_difference(x,y,-24)
        self.assertLess(float(disparity.abs().square().mean()),float((x-y).abs().square().mean()))
        with self.assertRaises(ValueError):
            r.run('train','bad','NPR0')
        with self.assertRaises(ValueError):
            r.run('train','lora','NPR7')
        self.assertEqual(len({m.first(k) for k in m.ARMS}),6)
