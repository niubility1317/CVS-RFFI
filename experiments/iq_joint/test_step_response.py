import unittest
import torch
import step_response as m
import step_response_run as r
from predict import modes


class ResponseTests(unittest.TestCase):
    def test_signed_actions_and_counterfactual(self):
        torch.manual_seed(86)
        for n in (256,8192):
            z=torch.randn(3,n,dtype=torch.complex64)
            s=z+.1*torch.randn_like(z)
            y=s+.1*torch.randn_like(z)
            w,_=m.nd.transplant(y,z)
            trials=m.interventions(z,w,s)
            self.assertEqual(trials.shape,(3,68,n))
            for i in range(m.DIRECTIONS):
                for j,scale in enumerate(m.LENGTHS[:-1]):
                    torch.testing.assert_close(trials[:,i*3+j],z+scale*(w[:,i+4]-z))
            torch.testing.assert_close(trials[:,51:],m.nd.transplant(s,z)[0][:,4:])
            torch.testing.assert_close(m.interventions(z,w,y)[:,51:],w[:,4:])

    def test_input_mapping_and_noise_sign(self):
        base=torch.randn(3,22,4)
        extra=torch.randn(3,68,4)
        anchor,raw,curve,signal=m.unpack(base,extra)
        torch.testing.assert_close(anchor[:,0],base[:,0])
        torch.testing.assert_close(raw[:,0],base[:,1])
        torch.testing.assert_close(curve[:,:,3],base[:,5:])
        torch.testing.assert_close(signal,base[:,5:]-extra[:,51:])
        torch.testing.assert_close(curve[:,:,:3].flatten(1,2),extra[:,:51])

    def test_step_choice_length_and_untouched(self):
        torch.manual_seed(9)
        z=torch.randn(7,256,dtype=torch.complex64)
        atoms=torch.randn(7,17,256,dtype=torch.complex64)
        scores=torch.zeros(5,7,17,4,2)
        scores[...,1]=1.
        for key in m.ARMS[:6]:
            self.assertTrue(torch.equal(m.choose(key,z,atoms,scores)[0],z))
        scores[:,:,0,0,0]=.6
        scores[:,:,1,0,0]=.7
        scores[:,:,2,2,0]=.5
        scores[:,:,2,3,0]=.4
        torch.testing.assert_close(m.choose("SIR2",z,atoms,scores)[0],z-.5*atoms[:,0])
        for key in ("SIR4","SIR5"):
            value=m.choose(key,z,atoms,scores)[0]
            torch.testing.assert_close((value-z).abs().norm(dim=1),.5*atoms[:,1].abs().norm(dim=1))
        _,w=m.choose("SIR3",z,atoms,scores)
        self.assertTrue((w[:,1]<0).all() and (w[:,2]>0).all())

    def test_fold_mask_and_swap_scope(self):
        torch.manual_seed(16)
        net=m.Curve()
        x=torch.randn(100,21,m.nd.FEATURES)
        iq=torch.randn(100,2048)
        observed=torch.randn(100,22,4)
        extra=torch.randn(100,68,4)
        for d in (observed,extra):
            d[...,0]=(d[...,0]>0).float()
        rx=torch.arange(100)%5
        rx[24:48]=rx[:24]
        info=torch.stack([rx]*4,1)
        out=net(x,iq)
        clean,parts=m.objective(out,observed,extra,rx,m.config("SIR12"))
        _,swapped=m.objective(out,observed,extra,rx,m.config("SIR18"))
        torch.testing.assert_close(parts[1:5],swapped[1:5])
        self.assertFalse(torch.equal(parts[5:],swapped[5:]))
        for g in torch.autograd.grad(clean,out):
            self.assertFalse(bool(g[rx,torch.arange(100)].any()))
        for key in m.ARMS[::6]:
            net.zero_grad(set_to_none=True)
            vals=r.step(net,[x,observed,info,iq,extra],torch.arange(100),m.config(key))
            self.assertTrue(torch.isfinite(vals).all())
        torch.testing.assert_close(m.exchange(extra)[48:],extra[48:])
        torch.testing.assert_close(m.exchange(m.exchange(extra)),extra)

    def test_ownership(self):
        for i,k in enumerate(m.ARMS):
            self.assertEqual(modes(k),["raw","restored"])
            self.assertEqual(m.group(k)[i%6],k)
            for side in ("lora","wisig"):
                t=r.metadata(side,k)
                self.assertEqual(t["updates"],0 if i%6 else 2400)
                self.assertEqual(t["base_bank"],str(r.b.RUNS/r.fixed.RUN/side))
                self.assertTrue(t["parent"].endswith("/"+side+"/SRK1/final.pt"))
                self.assertTrue(all("/"+side+"/" in x for x in t["sources"]))
        for args in [("train","lora","SIR1"),("score","lora","SIR0"),
                     ("predict","both","SIR0"),("train","wisig","NDT12")]:
            with self.assertRaises(ValueError):
                r.run(*args)
