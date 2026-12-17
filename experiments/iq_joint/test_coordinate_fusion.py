import unittest
from unittest.mock import patch
import torch
from coordinate_fusion import Recovery,ARMS,blend,orientation,remove_parallel,first,group
from coordinate_fusion_run import run,metadata
from iq_inverse import delay
from panel import SCREEN_ARMS
from predict import modes
import bindings as b


class CommonCoordinates(unittest.TestCase):
    def test_origin_and_shift(self):
        for n in (256,8192):
            z=torch.randn(6,n,dtype=torch.complex64)
            whole,local=orientation(z,z)
            self.assertTrue((whole<.01).all())
            self.assertTrue((local.mean(1)<.1).all())
            moved=delay(z,24)
            global_p,p=orientation(moved,z)
            self.assertTrue((global_p>.95).all())
            self.assertTrue((p.mean(1)>.85).all())
            for x,one in zip((global_p,p),orientation(moved[:1],z[:1]),strict=True):
                torch.testing.assert_close(x[:1],one)

    def test_real_orthogonal(self):
        z=torch.randn(5,256,dtype=torch.complex64)
        zero=torch.zeros_like(z)
        torch.testing.assert_close(remove_parallel(z,z),zero)
        torch.testing.assert_close(remove_parallel(1j*z,z),1j*z)
        torch.testing.assert_close(remove_parallel(z,zero),z)
        d=remove_parallel(torch.randn_like(z),z)
        check=(d*z.conj()).real.reshape(5,-1,64).sum(2)
        self.assertLess(check.abs().max().item(),1.e-5)

    def test_no_action_and_group(self):
        z=torch.randn(3,256,dtype=torch.complex64)
        zero=torch.zeros_like(z)
        a,t=orientation(z,z)
        for key in ARMS:
            self.assertTrue(torch.equal(blend(key,z,zero,zero,a,t),z))
            self.assertIn(key,group(first(key)))
            self.assertIn(key,SCREEN_ARMS)
            self.assertEqual(modes(key),["raw","restored"])
        torch.testing.assert_close(blend("CFX3",z,z,z,a,t),2*z)
        self.assertEqual(group("CFX16"),("CFX16",))
        self.assertTrue(all(not t.requires_grad for t in Recovery("CFX0",256).parameters()))

    def test_reject_crossed_models(self):
        for side in b.SIDES:
            for key in ARMS:
                m=metadata(side,key)
                self.assertTrue(all("/"+side+"/" in x for x in m["sources"]))
                self.assertFalse(m["g_updated"] or m["f_updated"] or m["target_reads"] or m["U_label_reads"])
        for op,s,key in (("bind","wisig","CFX1"),("train","lora","CFX4"),("score","lora","CFX0")):
            with self.assertRaises(ValueError):
                run(op,s,key)
        with patch("coordinate_fusion_run.load",return_value=None),patch.object(b,"read",return_value=metadata("wisig","CFX0")):
            for s,k in (("lora","CFX0"),("wisig","CFX4")):
                with self.assertRaises(ValueError):
                    run("predict",s,k)
