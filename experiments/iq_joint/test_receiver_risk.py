import unittest
import torch
import receiver_risk_run as r


class ReceiverTests(unittest.TestCase):
    def test_exclusion_history_and_floor(self):
        high=torch.zeros(2,5,5)
        high[1,:,2]=5
        one,two=r.Weighted(True,False),r.Weighted(True,False)
        baseline=one.weights(high)
        self.assertEqual(float(baseline.max()),.25)
        two.weights(high+torch.eye(5)*20000.)
        self.assertTrue(torch.equal(one.ema,two.ema))
        w=one.weights(torch.zeros_like(high))
        self.assertTrue(torch.equal(w,two.weights(high)))
        torch.testing.assert_close(w.sum(-1),torch.ones(2,5))
        self.assertFalse(bool(w.diagonal(dim1=1,dim2=2).any()))
        self.assertGreater(float(w[1,0,2]),.25)
        self.assertGreaterEqual(float(w[w>0].min()),.125)
        self.assertEqual(float(w[0,0,2]),.25)

    def test_uniform_reduces_to_original_and_gradients_isolated(self):
        torch.manual_seed(12)
        raw=torch.randn(5,100,2,61,8,requires_grad=True)
        t=torch.randn(100,61,11)
        t[...,0]=(t[...,0]>0).float()
        ids=torch.randint(0,61,(100,2))
        rx=torch.arange(100)%5
        w=torch.rand(100)+.5
        base=r.model.loss_terms(raw,t,ids,rx,w)
        uniform=r.model.loss_terms(raw,t,ids,rx,w,reducer=r.Weighted(False,False).reduce)
        torch.testing.assert_close(uniform,base)
        task=r.Weighted(True,True)
        for _ in range(2):
            a,b,_=r.model.loss_terms(raw,t,ids,rx,w,reducer=task.reduce)
        left=torch.autograd.grad(a.sum(),raw,retain_graph=True)[0]
        right=torch.autograd.grad(b.sum(),raw)[0]
        self.assertFalse(bool(left[...,6:].any()))
        self.assertFalse(bool(right[...,:6].any()))
        self.assertFalse(bool((left+right)[rx,torch.arange(100)].any()))
        self.assertTrue(bool(left.any() and right.any()))

    def test_top_four_excludes_self(self):
        raw=torch.zeros(5,100,2,61,8)
        raw[...,1]=torch.arange(61)/20
        valid=torch.ones(100,2,61,dtype=torch.bool)
        valid[...,60]=False
        loss=torch.zeros_like(raw[...,0])
        loss[...,56:60]=1
        loss[...,60]=1.e6
        a,b=r.Weighted(False,True).reduce(raw,valid,torch.arange(100)%5,torch.ones(100),loss,loss)
        torch.testing.assert_close(a,torch.full_like(a,.5*(1+4/60)))
        torch.testing.assert_close(a,b)

    def test_scenes_and_ownership(self):
        mass=r.scene_weight(torch.arange(-1,6))*torch.tensor([1,3,3,5,3,3,7])
        torch.testing.assert_close(mass,torch.tensor([1.,4,4,4,4,4,4]))
        for i,k in enumerate(r.ARMS):
            self.assertEqual(r.group(k)[i%12],k)
            for side in ("wisig","lora"):
                m=r.metadata(side,k)
                self.assertEqual(m["baseline"],"DHP"+str(12+i%12))
                self.assertTrue(m["signal"] and not m["hard"])
                self.assertEqual(m["updates"],0 if i%12 else 4800)
                self.assertIn("/"+side,m["context_bank"])
        for args in (("train","wisig","RBG1"),("score","lora","RBG0"),
                     ("predict","combined","RBG0"),("train","lora","DHP12")):
            with self.assertRaises(ValueError):
                r.run(*args)
