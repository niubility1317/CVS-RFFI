from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_packet_projection as p


class PacketProjectionTests(TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(2293)

    def test_full_packet_complex_scale_removed_but_differential_gain_survives(self):
        for n in (256, 8192):
            z = torch.randn(3, n, dtype=torch.complex64)
            u = torch.randn(3, 3, n, dtype=z.dtype)*.04
            gain = torch.randn(3, 3, 1, dtype=z.dtype)
            a = p.projector(u, z)
            b = p.projector(u+gain*z[:, None], z)
            torch.testing.assert_close(a, b, atol=2.e-6, rtol=5.e-6)
            ramp = torch.linspace(-1, 1, n)
            self.assertGreater(float(p.r.rms(p.projector((ramp*z)[:, None], z)).amin()), .4)
            full = z+p.render(a, z).sum(1)
            radial, phase = p.render(a, z)[:, :2].unbind(1)
            self.assertLess(float((radial*z.conj()).imag.abs().max()), 2.e-6)
            self.assertLess(float((phase*z.conj()).real.abs().max()), 2.e-6)
            self.assertGreater(float(phase.abs().max()), .001)
            torch.testing.assert_close(p.r.rms(full), p.r.rms(z))
            torch.testing.assert_close(p.render(2j*a, 2j*z), 2j*p.render(a, z))
            self.assertLess(float((p.r.rms(full-z)/p.r.rms(z)).max()), .024001)

    def test_ambiguous_parities_and_true_local_phase(self):
        z = torch.randn(4, 8192, dtype=torch.complex64)
        phase = torch.linspace(-.8, .8, 8192).exp()  # positive time-varying envelope
        drift = torch.polar(torch.ones_like(phase), phase.log())
        y = phase*z*drift
        new = p.local_turn(y, z)
        torch.testing.assert_close(new.abs(), y.abs())
        self.assertLess(float((new-phase*z).abs().mean()), .03)
        mixed = z.clone()
        mixed[:, 1::2] *= -1
        torch.testing.assert_close(p.local_turn(mixed, z), mixed)

    def test_factual_inference_and_counterfactuals_share_actual_dose(self):
        for n in (256, 8192):
            states = torch.randn(3, 5, n, dtype=torch.complex64)
            pair = states[:, (2, 4)]
            menu = pair[:, :, None].expand(-1, -1, 3, -1).clone()
            menu[:, :, 2] += .003*states[:, :2]
            menu[1, :, 2] = pair[1]
            allow = torch.tensor([[True, True], [False, False], [True, True]])
            net = p.r.Recovery().eval()
            data = dict(t=states, pair=pair, allow=allow, menu=menu)
            rec = []
            waves, missing, _, _ = p.predict(data, torch.tensor([0, 0, 1]), [net], rec)
            self.assertEqual(tuple(waves.shape), (3, 1, 18, n))
            self.assertFalse(missing.any())
            self.assertTrue((rec[0][..., 4:] < 1.e-5).all())
            values = dict(zip(p.h.ACTIONS, waves[:, 0].unbind(1), strict=True))
            ref = values["reference"]
            torch.testing.assert_close(ref[1], values["full"][1])
            for key in ("full", "refit_g", "refit_d"):
                torch.testing.assert_close(p.r.rms(values[key]), p.r.rms(ref))
            dose = p.r.rms(p.h.window(values["full"]-ref))
            for name in ("matched_d", "matched_g"):
                torch.testing.assert_close(dose, p.r.rms(p.h.window(values[name]-ref)), atol=1.e-6, rtol=2.e-5)
            torch.testing.assert_close(values["full"], values["natural_d"]+values["natural_g"]-values["shared"])
            # Held references are shared, private G stages should not affect the isolated D prediction.
            perturbed = states.clone()
            perturbed[:, 3:] *= 2.3j
            torch.testing.assert_close(p.estimate(net, states, ref)[:, :2], p.estimate(net, perturbed, ref)[:, :2])

    def test_matching_and_overlap_gradient_through_full_observations(self):
        states = torch.randn(5, 2, 5, 8192, dtype=torch.complex64)
        terms = torch.randn(5, 2, 2, 3, 8192, dtype=torch.complex64)*.05
        src, ref, target = p.sample([states, terms], torch.Generator().manual_seed(1), 2, "cpu")
        self.assertEqual(tuple(ref.shape), (2, 2, 2, 8192))
        same = torch.stack((ref*0, ref, ref), -2)
        opposite = torch.stack((ref*0, ref, -ref), -2)
        self.assertGreater(p.penalty(opposite, ref), p.penalty(same, ref))
        for mode in p.VARIANTS:
            net = p.r.Recovery()
            desired = p.targets(target, ref, mode)
            loss = p.objective(p.estimate(net, src, ref), desired, ref, mode)
            loss.backward()
            for path in [net.common, *net.arms]:
                grad = sum(x.grad.abs().sum() for x in path.parameters())
                self.assertTrue(torch.isfinite(grad) & (grad > 0))
