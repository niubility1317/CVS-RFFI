from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_output_reversal as r


class ReversalTests(TestCase):
    def setUp(self):
        torch.manual_seed(2283)
        torch.set_num_threads(2)

    def test_both_signs_and_reference_positions_stay_aligned(self):
        states = torch.randn(8, 2, 5, 1024, dtype=torch.complex64)
        refs = states[:, :, (2, 4)].transpose(1, 2)
        targets = torch.stack((refs, 2*refs, -3*refs), 3)
        xs, z, out = r.sample((states, targets), torch.Generator().manual_seed(8), 6, device="cpu")
        self.assertEqual(tuple(z.shape), (6, 2, 2, 256))
        torch.testing.assert_close(xs[:, 0], xs[:, 1])
        torch.testing.assert_close(z, out[:, :, :, 0])
        torch.testing.assert_close(xs[:, 0, :, 2], z[:, 0])
        torch.testing.assert_close(xs[:, 1, :, 4], z[:, 1])
        for mode in r.VARIANTS:
            net = r.Recovery()
            estimate = r.estimate(net, xs, z)
            loss = r.objective(estimate, out, z, mode)
            loss.backward()
            for path in [net.common, *net.arms]:
                total = sum(q.grad.abs().sum() for q in path.parameters())
                self.assertTrue(torch.isfinite(total) & (total > 0))

    def test_single_observation_does_not_use_reversal_or_foreign_stage(self):
        net = r.Recovery().eval()
        for n in (256, 8192):
            states = torch.randn(3, 5, n, dtype=torch.complex64)
            z = states[:, 2]
            first = r.estimate(net, states, z)
            changed = states.clone()
            changed[:, 3:] *= 2.j
            other = r.estimate(net, changed, z)
            torch.testing.assert_close(first[:, :2], other[:, :2])
            self.assertFalse(torch.equal(first[:, 2], other[:, 2]))
            torch.testing.assert_close(r.estimate(net, 2.j*states, 2.j*z), first*2.j)
            pair = states[:, (2, 4)]
            menu = pair[:, :, None].expand(-1, -1, 3, -1).clone()
            menu[:, :, 2] += .003*states[:, :2]
            menu[1, :, 2] = pair[1]  # As in the frozen grid, inactive dose is zero.
            data = dict(pair=pair, t=states, menu=menu, allow=torch.tensor([[1, 1], [0, 0], [1, 1]], dtype=torch.bool))
            waves, missing, dose, _ = r.predict(data, torch.tensor([0, 1, 1]), [net])
            self.assertEqual(tuple(waves.shape), (3, 1, 18, n))
            self.assertFalse(bool(missing.any()))
            self.assertTrue((dose[:, 0, 0] <= r.RADIUS+1.e-6).all())
            torch.testing.assert_close(waves[1, 0, 0], pair[1, 1])
            full = waves[:, 0, 0]-waves[:, 0, 13]
            for j in (3, 4):
                delta = waves[:, 0, j]-waves[:, 0, 13]
                torch.testing.assert_close(r.rms(r.h.window(full)), r.rms(r.h.window(delta)), atol=1e-6, rtol=2e-5)
