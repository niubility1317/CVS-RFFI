import unittest
import torch
import complex_wave as m
import complex_wave_run as r


class WaveformTests(unittest.TestCase):
    def test_window_roundtrip_and_gradients(self):
        model=m.Synthesizer()
        for n in (256,8192):
            x=torch.randn(3,n,dtype=torch.complex64,requires_grad=True)
            z=m.synthesize(m.analysis(x,model.window),model.window)
            torch.testing.assert_close(z,x,rtol=1.e-5,atol=1.e-5)
            z.abs().square().mean().backward()
            self.assertTrue(x.grad.isfinite().all() and x.grad.norm()>0)

    def test_zero_start_common_rotation_and_packet_isolation(self):
        torch.manual_seed(22)
        model=m.Synthesizer()
        y=torch.randn(4,256,dtype=torch.complex64)
        a=y+.3*torch.randn_like(y)
        self.assertEqual(float(model(y,a)[0].abs().max()),0.)
        with torch.no_grad():
            model.taps.weight.normal_(std=.05)
            model.mixer[-1].weight.normal_(std=.05)
        z,guard,*_=model(y,a)
        self.assertTrue((z.abs().mean((0,2))>0).all())
        torch.testing.assert_close(z[:1],model(y[:1],a[:1])[0],rtol=.0005,atol=1.e-5)
        torch.testing.assert_close(z*1j,model(y*1j,a*1j)[0],rtol=.0005,atol=1.e-5)
        for k in m.group("SCW20"):
            wave,index=m.choose(k,*m.proposals(a,z,guard))
            self.assertEqual(wave.shape,y.shape)
            if k=="SCW22":
                torch.testing.assert_close(wave,a+z.sum(1))
        guard.sum().backward()
        self.assertTrue(all(t.grad is None for n,t in model.named_parameters() if not n.startswith("guard.")))

    def test_no_self_teaching(self):
        a=torch.randn(4,2,13,6,160)
        p=torch.rand(4,2,13)
        x=torch.randn(13,6,160)
        y=torch.rand(13)
        left,right=r.centers(a,p,x,y)
        a[:,0]+=1.
        p[:,0]=1.
        fresh,confidence=r.centers(a,p,x,y)
        self.assertTrue(torch.equal(left[0],fresh[0]) and torch.equal(right[0],confidence[0]))
        self.assertFalse(torch.equal(left[1],fresh[1]))
        with self.assertRaises(ValueError):
            r.centers(a[:3],p,x,y)
        with self.assertRaises(ValueError):
            m.config("DTS23")
        with self.assertRaises(ValueError):
            r.draw_seed(8,0)

    def test_exact_pairing_and_budget(self):
        gen=torch.Generator().manual_seed(67)
        batches=list(r.batches(gen))
        self.assertEqual(len(batches),75)
        slots,clean=zip(*batches)
        self.assertEqual(torch.cat(slots).unique().numel(),2700)
        self.assertEqual(torch.cat(clean).unique().numel(),150)
        self.assertEqual(len({r.draw_seed(j,k) for j in range(8) for k in range(4)}),32)
        mask=torch.tensor([[0.,-1.,2.],[0.,4.,-1.]])
        amount=m.fraction(mask)
        self.assertEqual(m.select("SCW23",amount).tolist(),[0,4])
        self.assertTrue((amount>=0).all() and (amount<=1).all())
