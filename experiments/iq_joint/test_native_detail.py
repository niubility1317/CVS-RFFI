import unittest
import torch
import native_detail as m
import native_detail_run as r
from panel import SCREEN_ARMS
from predict import modes


class NativeTests(unittest.TestCase):
    def test_partitions_and_packet_isolation(self):
        torch.manual_seed(2)
        for n in (256,8192):
            z=torch.randn(3,n,dtype=torch.complex64)
            y=z+.4*torch.randn_like(z)
            waves,coh=m.transplant(y,z)
            self.assertTrue(torch.equal(waves[:,0],y))
            torch.testing.assert_close(m.tiles(z).sum(0),torch.ones(n))
            for s in (m.START,m.START+8):
                delta=(waves[:,s:s+8]-z[:,None]).sum(1)
                torch.testing.assert_close(delta,waves[:,4]-z,atol=2.e-6,rtol=3.e-5)
            x=m.local_features(y,z,waves,coh)
            solo=m.local_features(y[:1],z[:1],*m.transplant(y[:1],z[:1]))
            torch.testing.assert_close(solo,x[:1],atol=2.e-5,rtol=2.e-4)
            self.assertEqual(x.shape,(3,m.N,m.FEATURES))
            self.assertFalse(bool(m.physical_targets(y,y).any()))

    def test_zero_copy_and_local_combination(self):
        z=torch.randn(4,256,dtype=torch.complex64)
        y=z+.2*torch.randn_like(z)
        choices,_=m.transplant(y,z)
        scores=torch.zeros(5,4,m.N,2)
        scores[...,1]=1.
        for key in m.ARMS[:6]:
            self.assertTrue(torch.equal(m.choose(key,z,choices,scores)[0],z))
        scores[:,:,0,0]=.4
        self.assertTrue(torch.equal(m.choose("NDT0",z,choices,scores)[0],y))
        scores[:,:,m.START:,0]=1.
        for key in ("NDT3","NDT5"):
            out,w=m.choose(key,z,choices,scores)
            torch.testing.assert_close(out,choices[:,4],atol=2.e-6,rtol=3.e-5)
            self.assertFalse(bool(w[:,:m.START].any()))
        self.assertTrue(torch.equal(m.choose("NDT1",z,choices,scores)[0],y))

    def test_fold_isolation_and_real_step(self):
        torch.manual_seed(4)
        net=m.Estimator()
        x=torch.randn(100,m.N,m.FEATURES)
        iq=torch.randn(100,2048)
        effects=torch.randn(100,m.N+1,4)
        effects[...,0]=(effects[...,0]>0).float()
        noise=torch.rand(100,16)
        rx=torch.arange(100)%5
        rx[24:48]=rx[:24]
        for key in m.ARMS[::6]:
            net.zero_grad(set_to_none=True)
            out=net(x,iq)
            loss,parts=m.objective(out,effects,rx,noise,m.config(key))
            grads=torch.autograd.grad(loss,out,retain_graph=True)
            for t in grads:
                self.assertFalse(bool(t[rx,torch.arange(100)].any()))
            self.assertTrue(bool(parts.isfinite().all()))
            loss.backward()
            r.clip_folds(net)
        opt=torch.optim.AdamW(net.parameters(),lr=.0005)
        opt.step()
        self.assertTrue(all(torch.isfinite(p).all() for p in net.parameters()))

    def test_counterfactual_changes_only_noise_labels(self):
        torch.manual_seed(3)
        x=torch.randn(5,100,m.N,5)
        noise=torch.rand(100,16)
        predicted=noise[None].expand(5,-1,-1)
        out=x,predicted,torch.randn(5,100,4)
        target=torch.zeros(100,m.N+1,4)
        data=out,target,torch.arange(100)%5,noise
        _,parts=m.objective(*data,m.config("NDT12"))
        _,other=m.objective(*data,m.config("NDT18"))
        self.assertEqual(float(parts[5]),0.)
        self.assertGreater(float(other[5]),0.)
        torch.testing.assert_close(parts[1:5],other[1:5])
        torch.testing.assert_close(parts[6],other[6])

    def test_partitions_and_owners(self):
        for j,k in enumerate(m.ARMS):
            self.assertIn(k,SCREEN_ARMS)
            self.assertEqual(modes(k),["raw","restored"])
            self.assertEqual(m.group(k)[j%6],k)
            for s in ("wisig","lora"):
                t=r.metadata(s,k)
                self.assertEqual(t["updates"],0 if j%6 else 2400)
                self.assertTrue(all("/"+s+"/" in p for p in t["sources"]))
                self.assertEqual(t["origin"],m.ARMS[j//6*6])
                self.assertTrue(t["parent"].endswith("/"+s+"/SRK1/final.pt"))
        for args in (("train","wisig","NDT1"),("predict","both","NDT0"),
                     ("score","lora","NDT0"),("train","lora","CPR7")):
            with self.assertRaises(ValueError):
                r.run(*args)
