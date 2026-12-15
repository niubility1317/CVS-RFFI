import unittest
from unittest.mock import patch
import numpy as np
import torch
import bindings as b
import profile_spectrum as m
from predict import modes


class ProfileTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(3)

    def test_training_and_held_are_separate(self):
        def teacher(v):
            h = v[:, :12].flatten(1)
            return h[:, :6], h

        rng = np.random.default_rng(11)
        bank = rng.standard_normal((16,5,256,2)).astype(np.float32).view(np.complex64)[...,0]
        bank[:2] = np.nan
        bank[:,1:] = np.nan
        with patch.dict(b.ROLES, {"lora": (2,314)}), patch.dict(b.N, {"lora":256}), \
                patch.object(m, "PROFILE_PACKETS", 8), patch.object(b, "tensor", torch.tensor):
            p, q = m.fit_profiles("lora", bank, teacher, torch.view_as_real)
            torch.testing.assert_close(torch.stack([p.sum(), q.sum()]), torch.ones(2))
            self.assertGreater((p-q).abs().sum(), 0.)
            with self.assertRaises(ValueError):
                m.fit_profiles("lora",bank[1:],teacher,torch.view_as_real)
        x = torch.randn(19,256,dtype=torch.complex64)
        def exact(v):
            batch = x[:16] if len(v)==16 else x[16:]
            torch.testing.assert_close(v.norm(dim=1),batch.norm(dim=1))
            return torch.view_as_real(v)
        probes = m.attenuation_probe("lora", x, teacher, exact)
        self.assertAlmostEqual(sum(k["energy_fraction"] for k in probes),1.,places=5)
        self.assertTrue(all(0<=k["changes"]<=19 and np.isfinite(k["kl"]) for k in probes))

    def test_domain_rejection_and_frozen_state(self):
        meta = dict(side="wisig",reader=2026092701,source=str(b.PARENT/"wisig"),seed=m.SEED,
                    n=m.PROFILE_PACKETS,power=[1/256]*256,sensitivity=[0.,1/128]*128)
        for arm in m.ARMS:
            self.assertEqual(modes(arm),["raw","restored"])
            model = m.ProfileFilter(arm)
            for wrong in (dict(reader=2026092702),dict(source=str(b.PARENT/"lora")),dict(side="lora")):
                with self.assertRaises(ValueError):
                    model.set_profile("wisig",{**meta,**wrong})
            model.set_profile("wisig",meta)
            nxt = m.ProfileFilter(arm)
            nxt.load_state_dict(model.state_dict())
            self.assertEqual(torch.equal(nxt.density,nxt.importance),arm in ("M1","M3"))
            self.assertEqual(hasattr(nxt,"image"),arm in ("M3","M4"))

    def test_phase_and_single_packet(self):
        model = m.ProfileFilter("M4")
        with torch.no_grad():
            for layer in [model.image,model.transfer[-1],model.adapt]:
                layer.weight.normal_(std=.05)
        for n in (256,8192):
            z,p,q = torch.randn(3,3,n,dtype=torch.complex64)
            z[2].zero_()
            p[2].zero_()
            q[2].zero_()
            torch.testing.assert_close(m.mirror(model.analysis(z)),model.analysis(z.conj().resolve_conj()),
                                       atol=2e-6,rtol=1e-5)
            q.requires_grad_()
            first, pred = model(z,p,q)
            self.assertEqual(first.abs().sum(),0)
            self.assertEqual(pred[2].abs().sum(),0)
            rot = complex(.6,.8)
            torch.testing.assert_close(model(rot*z,rot*p,rot*q)[1],rot*pred,atol=3e-5,rtol=1e-4)
            torch.testing.assert_close(pred[:1],model(z[:1],p[:1],q[:1])[1],atol=3e-5,rtol=1e-4)
            pred.abs().mean().backward()
            self.assertTrue(torch.isfinite(q.grad).all())
            self.assertTrue(all(w.grad is not None and torch.isfinite(w.grad).all() for w in model.parameters()))
            self.assertGreater(model.image.weight.grad.abs().sum(),0.)
