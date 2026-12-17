import unittest
from unittest.mock import patch
import torch
import bindings as b
from export_shared import FingerprintSolve
from fingerprint_preserve import ARMS,Editor,feature_loss,preservation,relation,physical
from fingerprint_preserve_run import run,metadata
from panel import SCREEN_ARMS
from predict import modes


class Fingerprints(unittest.TestCase):
    def test_original_packet_and_chart(self):
        for n in b.N.values():
            y=torch.randn(2,n,dtype=torch.complex64)
            z0=.9*y+.1*torch.randn_like(y)
            net=Editor().eval()
            self.assertTrue(torch.equal(net(y,z0),z0))
            physical(net(y,z0),z0,y).backward()
            self.assertGreater(net.encode[-1].weight.grad.abs().sum().item(),0)
            with torch.no_grad():
                net.encode[-1].weight.normal_(std=.01)
                pred=net(y,z0)
                self.assertGreater((pred-z0).norm().item(),0.)
                torch.testing.assert_close(pred[1:],net(y[1:],z0[1:]))
                w=torch.stack((y,y,y,z0),1)
                chart=FingerprintSolve(net)
                args=(w[:1],torch.zeros(1,2))
                traced=torch.jit.trace(chart,args,check_trace=False)
                torch.testing.assert_close(traced(w[1:],args[1]),pred[1:])

    def test_common_and_complementary_gradients(self):
        h=torch.randn(50,160,requires_grad=True)
        scores=h[:,:6]
        features=h[:,None,None,:]*torch.randn(50,6,7,160)
        rel=relation(h.reshape(50,10,16))[:,None].expand(-1,6,-1,-1)
        target=torch.randn_like(features)
        teacher=torch.randn_like(scores)
        weights=torch.rand(50,3)+.1
        losses=[feature_loss(i,(scores,h,features,rel,None),target,torch.zeros_like(rel),
                             teacher,teacher,-teacher,weights) for i in range(1,16)]
        for i,v in enumerate(losses,1):
            g=torch.autograd.grad(v,h,retain_graph=True)[0]
            self.assertTrue(g.isfinite().all() and g.norm()>0,i)
        for i in (13,14,15):
            self.assertNotEqual(losses[i-1].item(),losses[11].item())

    def test_retain_and_repair(self):
        teacher=torch.tensor([[4.,0.]]).repeat(4,1)
        raw=teacher*torch.tensor([[1],[1],[-1],[-1]])
        base=teacher*torch.tensor([[1],[-1],[1],[-1]])
        self.assertEqual(preservation(teacher,teacher,raw,base).item(),0.)
        scores=(-teacher).requires_grad_(True)
        preservation(scores,teacher,raw,base).backward()
        self.assertTrue((scores.grad[:,0]<0).all())

    def test_wrong_side_and_objective(self):
        for side in b.SIDES:
            for j,key in enumerate(ARMS):
                self.assertIn(key,SCREEN_ARMS)
                self.assertEqual(modes(key),["raw","restored"])
                spec=metadata(side,key)
                self.assertEqual((spec["objective"],spec["teacher"]),(j,j>0))
                self.assertTrue(spec["parent"].endswith("/"+side+"/TC1/final.pt"))
                self.assertFalse(spec["f_updated"] or spec["U_label_reads"] or spec["target_reads"])
        with patch.object(b,"read",return_value=metadata("wisig","FP1")):
            for side,key in (("lora","FP1"),("wisig","FP0")):
                with self.assertRaises(ValueError):
                    run("predict",side,key)
        with self.assertRaises(ValueError):
            run("score","lora","FP1")
        with self.assertRaises(ValueError):
            run("train","wisig","TC1")
