import unittest
from unittest.mock import patch

import torch

import bindings as b
from action_surface import move
from band_space import spectral,waveform,norm
from panel import SCREEN_ARMS
from predict import modes
from twin_residual import ARMS,TwinEditor,component_loss,losses,design
from twin_residual_run import metadata,run,batch_order


class Twins(unittest.TestCase):
    def test_noise_and_channel_are_identifiable(self):
        x=torch.randn(5,256,dtype=torch.complex64).repeat(2,1)
        channel=.2*torch.randn(5,256,dtype=torch.complex64).repeat(2,1)
        n=.1*torch.randn_like(x)
        s=x+channel
        y=s+n
        self.assertLess(component_loss(n,channel,y,s,x,5).item(),1.e-10)
        self.assertGreater(component_loss(n.roll(5,0),channel,y,s,x,5).item(),1.)

    def test_pair_coverage_and_corruption(self):
        k=torch.arange(25).repeat(200)
        ids=torch.arange(200).repeat_interleave(25)
        scene=torch.where(k<18,k,(k-18)).clamp_max(5)
        info=torch.stack((ids,ids//40,k,scene),1)[torch.randperm(len(k))]
        batch=batch_order(info,torch.Generator())
        self.assertEqual(batch.shape,(100,50))
        self.assertEqual(torch.unique(batch).numel(),5000)
        self.assertTrue(torch.equal(info[batch[:,:12],0],info[batch[:,12:24],0]))
        info[batch[0,12],0]+=1
        with self.assertRaises(ValueError):
            batch_order(info,torch.Generator())

    def test_identity_initialization_and_single_packet(self):
        for n in (256,8192):
            y,a,z=torch.randn(3,4,n,dtype=torch.complex64)
            l,r=spectral(a),spectral(z)
            steps=torch.rand(4,1,2)
            base=waveform(move((l/norm(l),r/norm(r),norm(l),norm(r)),steps))
            w=torch.stack((y,a,z,base),1)
            for key in ("TR0","TR7"):
                net=TwinEditor(key)
                result=net(w,steps)[0]
                torch.testing.assert_close(result,base)
                if net.free:
                    with torch.no_grad():
                        net.detail.weight.normal_(std=.01)
                    full=net(w,steps)[0]
                    self.assertGreater((full-base).abs().mean().item(),.001)
                    torch.testing.assert_close(full[:1],net(w[:1],steps[:1])[0])
                def read(v):
                    return v.real[:,:6]
                loss,_=losses(net,w,steps,a,z,read(a),torch.stack([read(y),read(base)],1),read,2)
                loss.backward()
                for p in net.parameters():
                    self.assertTrue(p.grad.isfinite().all())
                for module in ([net.detail,net.channel,net.noise] if net.free else [net.global_edit]):
                    self.assertGreater(module.weight.grad.abs().sum().item(),0)

    def test_side_and_policy_binding(self):
        self.assertEqual(len({design(k) for k in ARMS}),8)
        for s in b.SIDES:
            for k in ARMS:
                self.assertIn(k,SCREEN_ARMS)
                self.assertEqual(modes(k),["raw","restored"])
                m=metadata(s,k)
                self.assertTrue(m["parent"].endswith("/"+s+"/TC1/final.pt"))
                self.assertFalse(m["f_updated"] or m["U_label_reads"] or m["target_reads"])
        with patch.object(b,"read",return_value=metadata("wisig","TR3")):
            for s,k in (("lora","TR3"),("wisig","TR7")):
                with self.assertRaises(ValueError):
                    run("predict",s,k)
        with self.assertRaises(ValueError):
            run("score","lora","TR7")
        with self.assertRaises(ValueError):
            run("train","wisig","TC1")
