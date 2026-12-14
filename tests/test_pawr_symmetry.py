from unittest import TestCase
from unittest.mock import patch
import torch

from experiments.pamf_lora_main import pawr_split_symmetry as m


class SymmetryTests(TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(410)

    def test_transforms_and_common_clock(self):
        for n in (256, 8192):
            # A constant waveform has an exact half-sample interpolation on this FFT grid.
            x = torch.ones(2, n, dtype=torch.complex64)
            torch.testing.assert_close(m.shift(x, .5), x)
            a = torch.zeros_like(x)
            a[:, n//2] = 1
            torch.testing.assert_close(m.shift(a, 1), a.roll(1, -1), atol=2e-6, rtol=2e-6)
            self.assertLess(float(m.shift(m.shift(a, .5), -.5)[:, n//2].sub(1.).abs().max()), .005)
            z = torch.randn_like(x)
            torch.testing.assert_close(m.register(-2j*z, z), z, rtol=2e-5, atol=2e-6)
            lag = torch.tensor([0, 24])
            timer = m.FixedLag(lag)
            with self.assertRaises(ValueError):
                timer.predict(z[:1])
            def stages(paths, clock, wave):
                stored = clock.predict(wave)
                torch.testing.assert_close(stored, lag)
                return None, None, wave[:, None].expand(-1, 5, -1), stored
            with patch.object(m.h.weak, "stages", stages):
                state = z[:, None].expand(-1, 5, -1)
                alt = m.orbit(z, state, (None, timer))
                self.assertEqual(alt.shape, (2, 2, 4, n))
                self.assertLess(float(alt[:, :, (1, 3)].abs().max()), 5e-6)

    def test_gradient_and_arm_isolation(self):
        for n in (256, 8192):
            net = m.ResponseNet()
            state = torch.randn(3, 5, n, dtype=torch.complex64)
            response = torch.randn(3, 2, 4, n, dtype=state.dtype)
            pair = state[:, (2, 4)]
            desired = m.p.local_turn(torch.randn_like(pair), pair)-pair
            values = (state, response, m.p.projector(desired.unsqueeze(2), pair).squeeze(2))
            x, ref, changes, target = m.sample(values, 2, torch.Generator().manual_seed(42), "cpu")
            pred = net(x, ref, changes)
            for j in (0, 1):
                altered, alt = x.clone(), changes.clone()
                altered[:, 1+2*j:3+2*j] += 1j
                alt[:, j] *= -1j
                torch.testing.assert_close(net(altered, ref, alt)[:, 1-j], pred[:, 1-j])
            loss = m.m.objective(pred, ref, target, "detail")+.12*m.t.angular_loss(pred, ref, target)
            loss.backward()
            self.assertTrue(all(t.grad is not None and torch.isfinite(t.grad).all() for t in net.parameters()))

    def test_trial_layout_and_signed_rewards(self):
        ref = torch.randn(3, 256, dtype=torch.complex64)
        fields = m.m.normalized(m.h.window(torch.randn(3, 2, 4, 256, dtype=ref.dtype)))
        trials = m.probes(ref, fields)
        self.assertEqual(trials.shape, (3, 33, 256))
        torch.testing.assert_close(trials[:, 1::4]+trials[:, 2::4], 2*ref[:, None].expand(-1, 8, -1))
        logits = torch.zeros(3, 33, 6)
        logits[..., 1] = 1.
        logits[0, 1+16+4*2+1, 0] = 2
        logits[1, 0, 0] = 2.
        y = m.rewards(logits, torch.zeros(3, dtype=torch.long))
        self.assertEqual(y[0, 1, 2, 0, 1, 1], 1)
        self.assertEqual(y[1, ..., 2].sum(), 32)
        units, picks = m.choose(fields, y[:, :, :, None].expand(-1, -1, -1, 4, -1, -1, -1))
        self.assertEqual(picks[0, 1], 5)
        torch.testing.assert_close(units[0, 3, 1], -fields[0, 1, 2])

    def test_disjoint_physical_folds(self):
        groups = torch.arange(3840) % 4
        x = torch.randn(3840, 2, 4)
        y = torch.randn(3840, 2, 4, 2, 2, 3)
        valid, choice = torch.ones(3840, dtype=torch.bool), torch.zeros(3840, dtype=torch.long)
        heads, _ = m.fit_gate((x, y, valid, groups, choice))
        self.assertEqual(len(heads[1]), 4)
        groups[-1] = 0
        with self.assertRaises(ValueError):
            m.fit_gate((x, y, valid, groups, choice))

    @torch.no_grad()
    def test_complete_readout_and_branch_order(self):
        def fake(data, k, *_):
            x = m.h.window(data["pair"][:, k])
            parts = x[:, None, :, None].expand(-1, 3, -1, 4, -1)*.0001
            solo = torch.stack((1j*x, x), 1)[:, None].expand(-1, 3, -1, -1, -1)*.003
            return parts, solo, None, None
        for n in (256, 8192):
            state = torch.randn(4, 5, n, dtype=torch.complex64)
            pair = state[:, (2, 4)]
            data = dict(t=state, pair=pair, allow=torch.tensor([[True, False], [False, True],
                                                               [False, True], [False, False]]))
            choice = torch.tensor([0, 1, 0, 1])
            net = m.ResponseNet()
            responses = torch.randn(4, 2, 4, n, dtype=state.dtype)
            with patch.object(m.v, "role_updates", fake):
                fields, cues, _, _ = m.candidates(data, 0, (), net, responses)
                a = cues.shape[-1]
                def heads(arm):
                    intercept = torch.zeros(4, 2, 2, 3)
                    intercept[arm, :, arm, 0] = 1.
                    return [(torch.zeros(a), torch.ones(a), torch.zeros(a, 48), intercept.flatten())]*4
                wave, old, active, err, picks, _ = m.infer(data, choice, (), net, [heads(0), heads(1)], responses)
                self.assertEqual(wave.shape, (4, 4, 11, n))
                self.assertTrue((picks == torch.tensor([0, 3])).all())
                self.assertLess(float(err.max()), 1e-6)
                ref = pair[torch.arange(4), choice]
                torch.testing.assert_close(wave[2:, :, :5], ref[2:, None, None].expand(-1, 4, 5, -1))
                torch.testing.assert_close(wave[:, :, 0], wave[:, :, 1]+wave[:, :, 2]-ref[:, None])
                torch.testing.assert_close(wave[:, :, 7]+wave[:, :, 8], 2*ref[:, None].expand(-1, 4, -1))
                torch.testing.assert_close(wave[:, :, 0]+wave[:, :, 9], 2*ref[:, None].expand(-1, 4, -1))
                torch.testing.assert_close(wave[:, :, 10]-ref[:, None], 4*(wave[:, :, 0]-ref[:, None]))
                torch.testing.assert_close(old, ref+.0004*ref)
                self.assertEqual(active.tolist(), [True, True, False, False])
        summary = m.compare(torch.zeros(6, 450, 6, dtype=torch.bool), torch.ones(6, 450, 4, 11, dtype=torch.bool), "wisig")
        self.assertEqual(summary["methods"]["protected"]["native"]["delta"], 2700)
