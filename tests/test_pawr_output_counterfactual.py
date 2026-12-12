from unittest import TestCase

import numpy as np
import torch

from experiments.pamf_lora_main import pawr_split_output_counterfactual as p
from leo_practical.channel import Config, ChannelStream, receiver_for_session


def synthetic_triplet(length):
    """Only generated IQ and two illustrative responses, no project dataset or checkpoint."""
    short = length == 256
    cfg = Config(fs_hz=25e6 if short else 1e6, fc_hz=2462e6 if short else 868.1e6,
                 scenario="practical_low_urban", processing_route="full", mode="post_sync",
                 equalization_enabled=False, reference_snr_db=30.,
                 boundary="reflect" if short else "require_context")
    rng = np.random.default_rng(2273+length)
    clean = np.exp(1j*np.cumsum(rng.normal(size=length)*.31)).astype(np.complex64)
    stream = ChannelStream(cfg, 2273, receiver_for_session(cfg, 2273, "synthetic"))
    offset = 0 if short else cfg.fractional_delay_half_length
    context = None if short else np.zeros(128, dtype=np.complex64)
    full, meta, trace = stream.process(np.pad(clean, (0, offset)), preceding_context=context,
                                       return_traces=True)
    gain = 10.**(meta["agc_gain_db"]/20.)
    signal, noise = trace["pre_agc_signal"], trace["pre_agc_noise"]
    crop = slice(offset, offset+length)
    direct = np.stack((full, (signal-noise)*gain, signal*gain)).astype(np.complex64)[:, crop]
    return torch.from_numpy(clean[None]), torch.from_numpy(direct[None])


class OutputCounterfactualTests(TestCase):
    def test_fixed_gain_reversal_and_reconstruction_in_native_output_frames(self):
        for length in (256, 8192):
            clean, true = synthetic_triplet(length)
            trio = p.training_triplet(true[:, 0], true[:, 2])
            torch.testing.assert_close(trio, true, rtol=2e-6, atol=1e-6)
            # A nonlinear response with memory provides a distinct second endpoint.
            response = torch.stack((trio, (trio+.12j*trio.roll(2, -1))/(1+.2*trio.abs().square())), 1)
            target, coherence = p.output_targets(response, clean)
            self.assertTrue((coherence > 0).all())
            actual = response[:, :, :2]+target.sum(3)
            # The sum recovers the clean shape up to one complex scalar per packet.
            scalar = (actual*clean.conj()).mean(-1, keepdim=True)/p._power(clean)
            torch.testing.assert_close(actual, scalar*clean, atol=2e-6, rtol=3e-6)
            torch.testing.assert_close(p._power(actual), p._power(response[:, :, :2]))
            swapped = p.output_targets(response[:, :, [1, 0, 2]], clean)[0]
            torch.testing.assert_close(swapped, target.flip(2))
            self.assertTrue((target[:, :, :, 0].abs().amax() > 0).item())

    def test_assignment_is_per_packet_not_per_sign_or_endpoint(self):
        gen = torch.Generator().manual_seed(2273)
        response = torch.randn(3, 2, 3, 96, dtype=torch.complex64, generator=gen)
        clean = torch.randn(3, 96, dtype=torch.complex64, generator=gen)
        target, _ = p.output_targets(response, clean)
        prediction = target.clone()
        prediction[0] = prediction[0].index_select(2, torch.tensor([0, 2, 1]))
        joint, branch = p.component_loss(prediction, target, response[:, :, :2])
        self.assertLess(float(joint+branch), 1.e-10)
        prediction[0, 0, 0] = target[0, 0, 0]
        joint, branch = p.component_loss(prediction.requires_grad_(), target, response[:, :, :2])
        self.assertLess(float(joint.detach()), 1.e-10)
        self.assertGreater(float(branch.detach()), 0)
        (joint+branch).backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_zero_noise_has_no_even_or_odd_noise_targets(self):
        x = torch.randn(4, 64, dtype=torch.complex64)
        response = p.training_triplet(x, x)[:, None].expand(-1, 2, -1, -1)
        target, _ = p.output_targets(response, x)
        self.assertLess(float(target.abs().amax()), 1e-6)
        with self.assertRaisesRegex(ValueError, "alignment"):
            p.output_targets(response*0, x)
