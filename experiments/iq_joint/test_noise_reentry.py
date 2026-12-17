import unittest
import torch
import bindings as b
from noise_reentry import (ARMS,KINDS,Sensor,Field,combine,consistency,first,group,
                           support,select,map_noise,agreement)
from noise_reentry_run import metadata,run
from iq_inverse import delay
from panel import SCREEN_ARMS
from predict import modes


class NoiseReentry(unittest.TestCase):
    def test_blind_spectrum_and_partition(self):
        for n in b.N.values():
            tone=torch.ones(2,n,dtype=torch.complex64)
            tone[1,::2]=-1.
            self.assertEqual(int(support(tone).sum()),2)
            y=torch.randn_like(tone)
            noise=torch.randn(5,2,n,dtype=y.dtype)
            other=torch.randn_like(noise)
            a,c,d,w=(select(k,y,noise,other) for k in KINDS)
            torch.testing.assert_close(c+d,a,rtol=1.e-5,atol=1.e-6)
            overlap=(c.conj()*d).sum(1).abs()/(c.norm(dim=1)*d.norm(dim=1)).clamp_min(1.e-6)
            self.assertLess(float(overlap.max()),1.e-5)
            for k in KINDS:
                torch.testing.assert_close(select(k,y,noise,other)[:1],
                     select(k,y[:1],noise[:,:1],other[:,:1]),rtol=1.e-4,atol=1.e-5)

    def test_fold_agreement(self):
        u=torch.randn(1,3,256,dtype=torch.complex64).expand(5,-1,-1).contiguous()
        torch.testing.assert_close(agreement(u,u),torch.ones(3,256),atol=2.e-5,rtol=1.e-5)
        self.assertTrue((agreement(u,-u)==0).all())
        self.assertTrue((agreement(u,torch.zeros_like(u))==0).all())

    def test_complex_gain_and_delay(self):
        y,n=torch.randn(2,4,256,dtype=torch.complex64)
        for lag in (0,-24):
            g=torch.tensor([.4+.7j,1.-.2j,-.3+.9j,.5+.5j])[:,None]
            z=delay(y,lag)*g
            torch.testing.assert_close(map_noise(y,z,n),delay(n,lag)*g,atol=2.e-5,rtol=1.e-5)
        phase=torch.arange(256)*.004
        rotation=torch.polar(torch.ones_like(phase),phase)
        for lag in (0,-24):
            z=delay(y,lag)*rotation
            torch.testing.assert_close(map_noise(y,z,n),delay(n,lag)*rotation,atol=2.e-5,rtol=1.e-5)

    def test_compatible_and_opposite_updates(self):
        y,n=torch.randn(2,4,256,dtype=torch.complex64)
        self.assertTrue((consistency(n,-n)==0).all())
        torch.testing.assert_close(consistency(n,n),torch.ones(4,256))
        torch.testing.assert_close(combine("consistent",y,y+n,-n),y+n)
        torch.testing.assert_close(combine("consistent",y,y+n,n),y)
        self.assertTrue((consistency(n*0,n*0)==0).all())

    def test_role_and_frozen_permissions(self):
        self.assertEqual(sum((group(k) for k in ARMS if first(k)==k),()),ARMS)
        for k in ARMS:
            self.assertIn(k,SCREEN_ARMS)
            self.assertEqual(modes(k),["raw","restored"])
            a,c=(metadata(s,k) for s in b.SIDES)
            for field in ("parent","sources","source","reader_seed"):
                self.assertNotEqual(a[field],c[field])
            self.assertFalse(a["g_updated"] or c["f_updated"] or a["steps"] or c["target_reads"])
        for args in (("bind","lora","SFD11"),("bind","wisig",ARMS[1]),("score","lora",ARMS[0]),
                     ("train","lora",ARMS[0]),("smoke","target",None)):
            with self.assertRaises(ValueError):
                run(*args)
        with self.assertRaises(ValueError):
            Sensor(Field("SFD0"))
        with self.assertRaises(ValueError):
            b.roles("wisig","U_s",labels=True)
