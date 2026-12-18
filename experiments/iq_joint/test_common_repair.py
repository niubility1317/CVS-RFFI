import unittest
import torch
import common_repair as m
import common_repair_run as r
from predict import modes
from panel import SCREEN_ARMS


class CommonTests(unittest.TestCase):
    def test_packet_and_frame_isolation(self):
        torch.manual_seed(4)
        gen=m.Generator().eval()
        for views in (1,6):
            x=torch.randn(5,views,2,256)
            a=torch.randn_like(x)
            torch.testing.assert_close(m.waveform(m.patches(x)),x)
            full=gen(x,a)
            separate=gen(x[:1],a[:1])
            for q,p in zip(full,separate,strict=True):
                torch.testing.assert_close(q[:1],p,atol=1.e-5,rtol=1.e-4)
            self.assertEqual(full[0].shape,x.shape)

    def test_labels_and_auxiliary_route(self):
        torch.manual_seed(7)
        x=torch.randn(100,1,2,256)
        targets=(torch.arange(100)%4,torch.randn(100),*[torch.randn_like(x) for _ in range(4)])
        net=m.Generator()
        for key in m.ARMS[::3]:
            net.zero_grad(set_to_none=True)
            pred=net(x,-x)
            value,stats=m.objective(pred,targets,m.config(key))
            value.backward()
            self.assertTrue(torch.isfinite(stats).all())
            self.assertTrue(net.noise[-1].weight.grad.abs().sum()>0)
            self.assertEqual(bool(stats[4]>0),key!="CPR0")
            self.assertEqual(bool(stats[5]>0),m.config(key)["simulate"])
            self.assertEqual(bool(stats[6]>0),m.config(key)["twins"])
        for state in (0,2):
            _,stats=m.objective(net(x,x),(torch.full((100,),state),*targets[1:]),m.config("CPR18"))
            self.assertEqual(float(stats[1]+stats[2]),0.)
            self.assertEqual(bool(stats[4]>0),state==0)

    def test_swap_only_matching_realizations(self):
        x=torch.arange(100)
        y=m.noise_target(x,True)
        self.assertTrue(torch.equal(y[24:48],x[:24]))
        self.assertTrue(torch.equal(y[48:],x[48:]))
        self.assertTrue(torch.equal(m.noise_target(y,True),x))
        self.assertTrue(torch.equal(m.noise_target(x,False),x))

    def test_rule_and_reference_consistency(self):
        z=torch.randn(3,16,dtype=torch.complex64)
        move=z*.2
        p=torch.tensor([[0.,.2],[.5,.2],[1.,.2]])
        for key,factor in zip(m.ARMS[:3],([1.,1.,1.],[0.,.5,1.],[0.,1.,1.]),strict=True):
            out,stats=m.choose(key,z,move,p)
            torch.testing.assert_close(out,z+torch.tensor(factor)[:,None]*move)
            torch.testing.assert_close(stats[:,0],torch.tensor(factor))
        self.assertGreater(float((out[-1]-z[-1]).abs().mean()/z[-1].abs().mean()),.012)

    def test_ownership_and_source(self):
        for j,k in enumerate(m.ARMS):
            self.assertIn(k,SCREEN_ARMS)
            self.assertEqual(modes(k),["raw","restored"])
            for s in ("lora","wisig"):
                d=r.metadata(s,k)
                self.assertEqual(d["updates"],2400 if j%3==0 else 0)
                self.assertTrue(all("/"+s+"/" in p for p in d["sources"]))
                self.assertTrue(d["parent"].endswith("/"+s+"/SRK1/final.pt"))
                self.assertEqual(d["origin"],m.ARMS[j//3*3])
        for args in (("train","lora","CPR2"),("predict","both","CPR0"),
                     ("score","lora","CPR0"),("train","wisig","SRK1")):
            with self.assertRaises(ValueError):
                r.run(*args)
