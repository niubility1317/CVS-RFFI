import unittest
import torch
from torch import nn
from lcf_prune import ARMS, Original, Recovery, Temporal
from lcf_prune_run import check_source, validate_freeze, old
from local_fusion import Editor, choose
from predict import modes
from score_lcf_prune import compare
import numpy as np


class CompressionTests(unittest.TestCase):
    def test_control_retains_conditioning_and_projection(self):
        torch.manual_seed(43)
        editor = Editor(False).eval()
        with torch.no_grad():
            # A newly created editor returns zero changes unless the heads are perturbed.
            for layer in (editor.field.mixer[-1], editor.field.taps):
                nn.init.normal_(layer.weight, std=.06)
            y, a = torch.randn(2, 3, 256, dtype=torch.complex64)
            waves, features = editor.observe(y, a)
            expected = choose("LCF1", a, waves, editor.values(features))[0]
            self.assertGreater((expected-a).abs().amax(), 1.e-5)
            light = Temporal(editor.field, False)
            torch.testing.assert_close(light(y, a), expected)
            self.assertFalse(any(n.startswith(("taps", "blend", "level")) for n in light.state_dict()))

    def test_deploy_shape_and_roles(self):
        net = Original("LCF1", 256)
        light = Recovery(ARMS[0], 256, net)
        thin = Recovery(ARMS[1], 256, net)
        sizes = [sum(p.numel() for p in m.parameters()) for m in (net, light, thin)]
        self.assertTrue(sizes[0] > sizes[1] > sizes[2])
        self.assertEqual(thin.field.stationary[0].out_features, 96)
        self.assertFalse(any(p.requires_grad for p in thin.base.parameters()))
        with self.assertRaises(ValueError):
            thin(torch.ones(2, 8192, dtype=torch.complex64))
        for k in ARMS:
            self.assertEqual(modes(k), ["raw", "restored"])

    def test_wrong_parent_and_partial_freeze(self):
        spec = dict(side="wisig", stage="LCF1", steps=2400, seed=2026124201, rule="local",
                    origin="LCF0", U_label_reads=0, target_reads=0, f_updated=False)
        check_source(spec, spec)
        for k, v in (("side","lora"), ("rule","fusion"), ("target_reads",1), ("U_label_reads",1)):
            with self.assertRaises(ValueError):
                check_source(dict(spec, **{k: v}), spec)
        meta = dict(side="wisig", arm="LCP3", steps=600, parent=old.RUN, seed=2026124201,
                    target_reads=0, U_label_reads=0, f_updated=False)
        validate_freeze("wisig", "LCP3", meta)
        for k, v in (("steps",599), ("arm","LCP2"), ("side","lora"), ("f_updated",True)):
            with self.assertRaises(ValueError):
                validate_freeze("wisig", "LCP3", dict(meta, **{k:v}))

    def test_paired_counts_exclude_clean(self):
        raw = np.zeros((7, 3, 3))
        cand = raw.copy()
        cand[0, 0, 1] = 1
        cand[1, :, 1] = 1
        info = compare(cand, raw, np.array([0, 1, 1]), np.array(["a", "a", "b"]))
        self.assertEqual(info["clean"]["net"], -1)
        self.assertEqual([info["six"][k] for k in ("fix", "harm", "net")], [2, 1, 1])
