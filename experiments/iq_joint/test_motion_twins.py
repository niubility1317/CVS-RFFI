import unittest
import torch
import bindings as b
from motion_twins import ARMS,Motion,features,group,paired_order,objective
from motion_twins_run import run,metadata
from predict import modes


def schedule():
    return torch.tensor([(i,i//160,k,-1 if k==24 else (k%6)) for i in range(800) for k in range(25)])


class TwinMotion(unittest.TestCase):
    def test_pairs_exhaust_bank(self):
        info=schedule()
        order=paired_order(info,torch.Generator())
        self.assertEqual(order.shape,(200,100))
        self.assertTrue(torch.equal(order.flatten().sort().values,torch.arange(20000)))
        a,b=info[order[:,:24]],info[order[:,24:48]]
        self.assertTrue(torch.equal(a[:,:,[0,1,3]],b[:,:,[0,1,3]]))
        self.assertTrue(torch.equal(a[:,:,2]+18,b[:,:,2]))
        self.assertTrue((a[:,0,1]!=a[:,12,1]).all())
        info[18,3]=-1
        with self.assertRaises(ValueError):
            paired_order(info,torch.Generator())

    def test_features_no_neighbors(self):
        for n in b.N.values():
            y=torch.randn(4,n,dtype=torch.complex64)
            z=torch.randn_like(y)
            x=features(y,z,True)
            self.assertEqual(x.shape,(4,16,90))
            torch.testing.assert_close(x[:,:,:26],features(y,z,False))
            torch.testing.assert_close(x[:1],features(y[:1],z[:1],True),atol=3.e-5,rtol=1.e-4)

    def test_delta_only_uses_train_receivers(self):
        net=Motion(90)
        x=torch.randn(100,16,90)
        gains=torch.randn(100,12,2)
        truth=torch.rand(100,16,2)
        rx=torch.zeros(100,dtype=torch.long)
        normal=objective(net,x,gains,truth,rx,False)
        twin=objective(net,x,gains,truth,rx,True)
        self.assertGreater(twin,normal)
        twin.backward()
        for p in net.parameters():
            self.assertTrue(p.grad.isfinite().all())
            self.assertEqual(p.grad[0].abs().sum(),0.)
        self.assertGreater(net.encoder[0].weight.grad[1:].abs().sum(),0.)

    def test_independent_readers_and_stage(self):
        self.assertEqual(sum((group(k) for k in ARMS[::2]),()),ARMS)
        for k in ARMS:
            a,l=(metadata(s,k) for s in ("wisig","lora"))
            for j in ("parent","bank","source_bank","reader_seed"):
                self.assertNotEqual(a[j],l[j])
            self.assertEqual(modes(k),["raw","restored"])
        for args in (("score","lora",ARMS[0]),("train","lora","MTF0"),
                     ("predict","wisig",ARMS[1]),("smoke","target",None)):
            with self.assertRaises(ValueError):
                run(*args)
