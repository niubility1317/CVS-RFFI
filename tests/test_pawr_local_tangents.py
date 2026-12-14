from unittest import TestCase
from unittest.mock import patch
import torch

from experiments.pamf_lora_main import pawr_split_local_tangents as m


class LocalTangentTests(TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(970)

    def test_transport_and_private_paths(self):
        for n in (256, 8192):
            ref = torch.randn(2, n, dtype=torch.complex64)
            source = torch.randn(2, 5, n, dtype=ref.dtype)
            torch.testing.assert_close(m.transport(2j*ref[:, None], ref)[:, 0], ref, atol=2e-6, rtol=2e-5)
            net = m.Innovation()
            out = net(source, ref)
            for j in range(2):
                changes = source.clone()
                changes[:, 1+2*j:3+2*j] *= 1j
                torch.testing.assert_close(net(changes, ref)[:, 1-j], out[:, 1-j])
            torch.testing.assert_close(net(1j*source, 1j*ref), 1j*out, atol=4e-6, rtol=2e-5)
            err = source[:, 0]
            loss = m.angular_loss(out, ref, err)+m.m.objective(out, ref, err, "detail")
            loss.backward()
            self.assertTrue(all(t.grad is not None and torch.isfinite(t.grad).all() for t in net.parameters()))

    def test_walsh_perturbation_recovers_known_linear_derivative(self):
        for n in (256, 8192):
            ref, probe = torch.randn(2, 3, n, dtype=torch.complex64)
            fields = m.h.window(torch.randn(3, 2, 2, n, dtype=ref.dtype))
            waves = m.probe_waveform(ref, ref, fields)
            torch.testing.assert_close(waves[:, 1:17]+waves[:, 17:], (2*ref[:, None]).expand(-1, 16, -1))
            logits = ((waves-ref[:, None])*probe[:, None].conj()).real.sum(-1)
            actual = m.decode(logits)
            step = (fields*m.r.rms(m.h.window(ref))[:, None, None]).flatten(-2)
            expect = ((step*probe[:, None, None].conj()).real.unflatten(-1, (4, -1)).sum(-1)*.003).transpose(-1, -2)
            torch.testing.assert_close(actual, expect, atol=9e-6, rtol=2e-4)
        with self.assertRaises(ValueError):
            m.decode(torch.zeros(1, 32))

    def test_steering_has_local_support_and_fixed_rms(self):
        for n in (256, 8192):
            anchor, a, b = m.m.normalized(m.h.window(torch.randn(3, 2, 2, n, dtype=torch.complex64)))
            tangents = torch.stack([m.orthogonal(z, anchor) for z in (a, b)], 2)
            dot = (tangents.conj()*anchor[:, :, None]).real.mean(-1)
            self.assertLess(float(dot.abs().max()), 1.e-6)
            scores = torch.zeros(2, 2, 4, 2, 4)
            scores[:, 0, 2, 0] = 1
            out = m.steer(anchor, tangents, scores)
            torch.testing.assert_close(m.r.rms(out), torch.ones_like(out[..., :1].real))
            torch.testing.assert_close(out[:, 1], anchor)
            torch.testing.assert_close(out[:, :, 1], anchor[:, None, 1].expand_as(out[:, :, 1]))
            left = anchor.shape[-2]//2
            torch.testing.assert_close(out[:, 0, :, :left], anchor[:, :, :left])
            self.assertGreater(float((out[:, 0]-anchor).abs().max()), .1)

    def test_full_and_withdrawal_summary(self):
        fixed = torch.zeros(6, 450, 7, dtype=torch.bool)
        fixed[0, :4, 1] = True
        fixed[0, :2, 6] = True
        hits = torch.zeros(6, 450, 4, 7, dtype=torch.bool)
        hits[0, :3, 3, 0] = True
        hits[0, 2, 3, 1] = True
        hits[0, :4, 3, 4] = True
        row = m.compare(fixed, hits, "lora")["methods"]["stable"]
        self.assertEqual(row["native"]["delta"], -1)
        self.assertEqual(row["v40"]["delta"], 1)
        self.assertEqual(row["natural"][0]["delta"], 2)
        self.assertEqual(row["matched"][1]["delta"], -1)

    def test_gate_and_packet_folds(self):
        groups = torch.arange(3840) % 4
        x = torch.randn(3840, 2, 4, 5)
        y = x[..., :2].clone()
        valid = torch.ones(3840, dtype=torch.bool)
        picks = torch.zeros(3840, dtype=torch.long)
        models, info = m.fit_gate((x, y, valid, groups, picks))
        self.assertGreater(info["association"][0][0], .9)
        gate = m.v.c.deploy([models], "cpu")[0]
        self.assertEqual(m.d.r.estimate(gate[0], x[:2, 0], False).shape, (2, 4, 2, 4))
        groups[965] = 0
        with self.assertRaises(ValueError):
            m.fit_gate((x, y, valid, groups, picks))

    @torch.no_grad()
    def test_real_subspace_shapes_and_bypass(self):
        for n in (256, 8192):
            t = torch.randn(4, 5, n, dtype=torch.complex64)
            pair = t[:, (2, 4)]
            data = dict(t=t, pair=pair, allow=torch.tensor([[True, False], [True, True],
                                                         [False, True], [False, False]]))
            choice = torch.tensor([0, 1, 0, 1])
            filters = [m.m.Pair(), m.m.Pair()]
            def frozen(data, k, *unused):
                x = m.h.window(data["pair"][:, k])
                parts = x[:, None, :, None].expand(-1, 3, -1, 4, -1)*.0001
                solo = x[:, None, None].expand(-1, 3, 2, -1, -1)*.001
                return parts, solo, None, None
            def mock_ridge(a, width):
                return [(torch.zeros(a), torch.ones(a), torch.zeros(a, width), torch.ones(width))]
            with patch.object(m.v, "role_updates", frozen):
                axes, feat, _ = m.m.arm_bank(data, 0, (), filters)
                previous = (filters, [[mock_ridge(feat.shape[-1], 3)]*2]*2)
                net = m.Innovation()
                _, _, features, _, _ = m.basis(data, 0, (), previous, net)
                gates = [mock_ridge(features.shape[-1], 2)]*2
                wave, _, _, active, error, _ = m.infer(data, choice, (), previous, net, gates)
                self.assertEqual(wave.shape, (4, 4, 7, n))
                self.assertEqual(active.tolist(), [True, True, False, False])
                self.assertLess(float(error.max()), 1.e-6)
                ref = pair[torch.arange(4), choice]
                torch.testing.assert_close(wave[2:, :, :5], ref[2:, None, None].expand(-1, 4, 5, -1))
                torch.testing.assert_close(wave[:, :, 0], wave[:, :, 1]+wave[:, :, 2]-ref[:, None])
