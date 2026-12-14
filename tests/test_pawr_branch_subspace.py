from unittest import TestCase
from unittest.mock import patch
import torch

from experiments.pamf_lora_main import pawr_split_branch_subspace as m


class BranchSubspaceTests(TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(170)

    def test_own_stages_equivariance_and_gradients(self):
        for size in (256, 8192):
            t = torch.randn(2, 5, size, dtype=torch.complex64)
            ref = torch.randn(2, size, dtype=t.dtype)
            net = m.Pair()
            pred = net(t, ref)
            torch.testing.assert_close(net(1j*t, 1j*ref), 1j*pred, atol=3e-6, rtol=2e-5)
            for j in range(2):
                altered = t.clone()
                altered[:, 1+2*j:3+2*j] *= 2
                torch.testing.assert_close(net(altered, ref)[:, 1-j], pred[:, 1-j])
            for mode in m.MODES:
                net.zero_grad(set_to_none=True)
                loss = m.objective(net(t, ref), ref, t[:, 0], mode)
                loss.backward()
                self.assertTrue(all(z.grad is not None and torch.isfinite(z.grad).all() for z in net.parameters()))

    def test_reference_independence_and_matched_replay(self):
        for n in (256, 8192):
            t = torch.randn(4, 5, n, dtype=torch.complex64)
            pair = t[:, (2, 4)]
            allow = torch.tensor([[True, False], [True, True], [False, True], [False, False]])
            data = dict(t=t, pair=pair, allow=allow)
            choice = torch.tensor([0, 1, 0, 1])
            nets = [m.Pair(), m.Pair()]

            def frozen(data, k, *unused):
                x = m.h.window(data["pair"][:, k])
                parts = x[:, None, :, None].expand(-1, 3, -1, 4, -1)*.0001
                solo = x[:, None, None].expand(-1, 3, 2, -1, -1)*.001
                return parts, solo, None, None

            with patch.object(m.v, "role_updates", frozen):
                axes, feat, _ = m.arm_bank(data, 0, (), nets)
                probes = m.probe_waves(pair[:, 0], axes)
                torch.testing.assert_close(probes[:, 1:7]+probes[:, 7:], 2*probes[:, :1].expand(-1, 6, -1))
                a = feat.shape[-1]
                model = [(torch.zeros(a), torch.ones(a), torch.zeros(a, 3), torch.ones(3))]
                wave, old, active, err, _ = m.infer(data, choice, (), nets, [[model, model]]*2)
                self.assertEqual(wave.shape, (4, 4, 7, n))
                self.assertEqual(active.tolist(), [True, True, False, False])
                self.assertLess(float(err.detach().max()), 1e-6)
                ref = pair[torch.arange(4), choice]
                torch.testing.assert_close(wave[2:, :, :5], ref[2:, None, None].expand(-1, 4, 5, -1))
                torch.testing.assert_close(wave[:, :, 0], wave[:, :, 1]+wave[:, :, 2]-ref[:, None])
                torch.testing.assert_close(old, ref+.0004*ref)

    def test_correlated_basis_and_sign_order(self):
        x = torch.randn(5, 3, 32, dtype=torch.complex128)
        x[:, 2] = x[:, 0]
        y = torch.randn(5, 3, dtype=torch.float64)
        got = m.solve_axes(x, y)
        gram = (x @ x.mH).real/32+.25*torch.eye(3)
        wanted = ((torch.linalg.inv(gram) @ y[..., None])*x).sum(1)
        torch.testing.assert_close(got, wanted)
        logits = torch.zeros(2, 13, 6)
        logits[0, 2, 0] = 1
        logits[1, 11, 0] = 1
        scores, _ = m.slope(logits, torch.zeros(2, dtype=torch.long))
        self.assertGreater(scores[0, 0, 1], 0)
        self.assertLess(scores[1, 1, 1], 0)
        self.assertEqual(int((scores != 0).sum()), 2)

    def test_gate_pairing(self):
        feats = torch.randn(3840, 2, 2, 4)
        scores = torch.randn(3840, 2, 2, 3)
        hit = torch.rand(3840, 2, 13) > .5
        valid = torch.ones(3840, 2, dtype=torch.bool)
        groups = torch.arange(3840) % 4
        params, _ = m.fit_gate((feats, scores, hit, valid, groups))
        self.assertEqual(len(m.v.c.deploy(params, "cpu")[0][1]), 4)
        groups[-1] = 0
        with self.assertRaises(ValueError):
            m.fit_gate((feats, scores, hit, valid, groups))
