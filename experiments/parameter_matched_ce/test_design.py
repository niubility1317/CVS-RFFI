import sys
from pathlib import Path
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'code'))
from .design import PARAMS, build, SEEDS
from experiments.pamf_paper_completion.plan import make_plan, validate_config, RUN, CE_VARIANT


class Match(TestCase):
    def test_ordinary_native_heads(self):
        import torch
        torch.set_num_threads(2)
        for variant in PARAMS:
            net = build(variant, SEEDS[0])
            x = torch.randn(3, 2, 256)
            scores = net(x)
            self.assertEqual(scores.shape, (3, 6))
            torch.nn.functional.cross_entropy(scores, torch.arange(3)).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_rejects_mismatched_reference(self):
        row = next(r for r in make_plan()['rows'] if r['family'] == 'architecture')
        c = dict(run_id=RUN, row_id=row['row_id'], model_seed=row['model_seed'], paper_row=row,
                 method='standard_ce_baselines', variant=CE_VARIANT, epochs=200, batch_size=128, lr=.0002,
                 lr_min=1e-6, weight_decay=.0001, drop_last=False, augmentation=False, domain_backbone=False,
                 extra_losses=[], selection='fixed_last_epoch', split_seed=392005)
        validate_config(c)
        for change in (dict(epochs=50), dict(augmentation=True), dict(truth='denied'),
                       dict(initial_checkpoint='forbidden'), dict(split_seed=42), dict(extra_losses=['KD'])):
            with self.assertRaises(ValueError):
                validate_config(dict(c, **change))

    def test_early_scoring_rejected(self):
        import tempfile
        import numpy as np
        from experiments.standard_ce_baselines.score import preflight
        from experiments.cric_dura_comparison.io import write
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savez(folder/'index.npz', ids=np.arange(3))
            write(folder/'complete.json', dict(status='PREDICTIONS_COMPLETE', views=['clean'], count=2,
                                                query_fit=False, truth_read=False))
            with self.assertRaisesRegex(ValueError, 'Truth closed'):
                preflight(dict(capsule=tmp, prediction_output=tmp))
