import unittest
import torch
import anchor_state
from predict import modes
import pdv_distill as m
import pdv_distill_run as task


class TestCompression(unittest.TestCase):
    def test_restricted_decision_matches_both_reference_modes(self):
        torch.manual_seed(128)
        h = anchor_state.StatusNet()
        net = m.Decision(h, False)
        x = torch.randn(25, m.joint.FEATURES)
        r = torch.tensor([0, m.joint.CONTROL, 0, m.joint.CONTROL, 0]*5)
        q = m.pdv.scores(h(x, r), r)
        scores = net(x, r)
        torch.testing.assert_close(scores, m.teacher_scores(h, x, r))
        self.assertTrue(torch.equal(m.choose(scores, r), m.pdv.select(q, r, "base_fixed")))
        self.assertTrue(torch.equal(m.choose(torch.zeros_like(scores), r), r))

    def test_fold_does_not_receive_held_receiver_gradient(self):
        x = torch.randn(5, 10, 8, requires_grad=True)
        rx = torch.arange(10) % 5
        teacher = torch.randn_like(x)
        effect = torch.ones(10, 8)
        m.decision_loss(x, teacher, effect, rx, True).backward()
        for i in range(5):
            self.assertEqual(float(x.grad[i, rx == i].abs().max()), 0.)
            self.assertGreater(float(x.grad[i, rx != i].abs().max()), 0.)

    def test_ridge_recovers_linear_residual(self):
        h = torch.randn(192, 16)
        y = h @ torch.randn(16, 7) + torch.randn(7)
        w, b = task.ridge_correction(h, y)
        self.assertLess(float((y-h@w.T-b).square().mean()), float(y.square().mean())*.0001)

    def test_contract(self):
        for k in m.ARMS:
            self.assertEqual(modes(k), ["raw", "restored"])
            meta = task.frozen_meta("lora", k)
            task.validate_meta(k, "lora", meta)
            for field, bad in (("side","wisig"),("U_label_reads",1),("target_reads",1),
                               ("steps", 9),("f_updated",True),("parent","other")):
                with self.assertRaises(ValueError):
                    task.validate_meta(k, "lora", dict(meta, **{field: bad}))
        with self.assertRaises(ValueError):
            m.config("LCF1")

    def test_all_fold_parameters_have_gradients(self):
        h = m.Decision(anchor_state.StatusNet(), True)
        x = torch.randn(10, m.joint.FEATURES)
        y = h(x, torch.tensor([0, m.joint.CONTROL]*5))
        y.square().sum().backward()
        self.assertTrue(task.clip_folds(h).isfinite().all())

    def test_separate_decision_and_context_ownership(self):
        net = m.Recovery("PDP1", 256)
        self.assertFalse(any(p.requires_grad for p in net.parameters()))
        self.assertEqual(net.base.natural.context[0].weight.shape, (5, 2048, 32))
        with self.assertRaises(ValueError):
            net(torch.zeros(1, 8192, dtype=torch.complex64))
