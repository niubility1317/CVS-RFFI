import unittest
import torch
import bindings as b
from panel import SCREEN_ARMS
from predict import modes
from direction_student import (ARMS,Analysis,Predictor,Recovery,group,first,config,
                               pack,unpack,decode,objective)
from direction_student_run import run,metadata


class DirectionTest(unittest.TestCase):
    def test_native_coordinates_no_packet_dependence(self):
        torch.manual_seed(17)
        for n in b.N.values():
            z=torch.randn(3,n,dtype=torch.complex64)
            torch.testing.assert_close(unpack(pack(z)),z)
            for rank in (True,False):
                core=Predictor(rank).eval()
                a=core(pack(z),pack(z*1j))
                single=core(pack(z[:1]),pack(z[:1]*1j))
                for i in range(3):
                    torch.testing.assert_close(single[i],a[i][:1],rtol=3.e-4,atol=2.e-5)

    def test_direction_and_keep(self):
        z,d=torch.randn(2,3,256,dtype=torch.complex64)
        p=torch.tensor([.49,.50,.9])
        size=torch.tensor([-4.,-3.,-5.])
        for key in ARMS[::2]:
            a=decode(z,d,p,size,key)
            g=decode(z,d,p,size,group(key)[1])
            self.assertTrue(torch.equal(g[0],z[0]))
            torch.testing.assert_close(a-z,(decode(z,d,torch.ones_like(p),size,key)-z)*p[:,None])
            torch.testing.assert_close(g[1:],decode(z,d,torch.ones_like(p),size,key)[1:])
            torch.testing.assert_close(decode(z,2*d,p,size,key),a)

    def test_noise_swaps_are_not_equivalent(self):
        torch.manual_seed(73)
        x=torch.randn(100,1,2,256)
        z=torch.zeros(100)
        m=torch.ones(100,dtype=torch.bool)
        def compare(y,variant):
            return objective((y,z,z),x,m,z,z+1,config(variant))[1][-1]
        flipped=torch.cat((x[24:48],x[:24],x[48:]))
        self.assertEqual(float(compare(x,"DGR2")),0.)
        self.assertGreater(float(compare(flipped,"DGR2")),1.)
        self.assertEqual(float(compare(flipped,"DGR0")),0.)

    def test_no_required_repairs_and_oriented_field(self):
        x=torch.randn(100,1,2,256)
        z=torch.zeros(100)
        need=z.bool()
        def compute(y,k):
            return objective((y,z,z),x,need,z,z+1,config(k))
        self.assertTrue(compute(x,"DGR2")[0].isfinite())
        self.assertEqual(float(compute(x,"DGR2")[1][2]),0.)
        self.assertLess(float(compute(-x,"DGR14")[1][1]),1.e-5)
        self.assertGreater(float(compute(x,"DGR14")[1][1]),1.9)

    def test_no_pamf_and_activation_under_inference_mode(self):
        model=Recovery("DGR4",256).eval().requires_grad_(False)
        self.assertFalse(any(tag in name for name in model.state_dict() for tag in ("reader.","id_backbone.")))
        with torch.inference_mode():
            z=torch.randn(3,256,dtype=torch.complex64)
            d,p,a=model.action(z,z)
            torch.testing.assert_close(d,unpack(model.head(pack(z/z.abs().square().mean(1,True).sqrt()),pack(z))[0]))
        with self.assertRaises(ValueError):
            Analysis(8192)(z)

    def test_role_contract_and_unique_owners(self):
        self.assertEqual(sum((group(k) for k in ARMS[::2]),()),ARMS)
        for k in ARMS:
            self.assertIn(k,SCREEN_ARMS)
            self.assertEqual(modes(k),["raw","restored"])
            a,c=(metadata(s,k) for s in b.SIDES)
            self.assertEqual(a["updates"],2400 if first(k)==k else 0)
            self.assertEqual(a["origin"],first(k))
            for name in ("source","parent","sources","reader_seed","bank","paired_bank","field_bank"):
                self.assertNotEqual(a[name],c[name])
            self.assertFalse(a["f_updated"] or c["target_reads"] or c["U_label_reads"])
        for args in (("train","wisig","IPP0"),("score","lora",ARMS[0]),
                     ("train","lora",ARMS[3]),("smoke","target",None)):
            with self.assertRaises(ValueError):
                run(*args)
