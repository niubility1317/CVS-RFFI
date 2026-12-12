"""Same-domain recovery and gate supervision without the Torch NumPy bridge."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiments.pamf_lora_main import pawr_split_separate_utilities as u


class SeparateUtilitiesTest(unittest.TestCase):
    def test_teacher_fitting_only_without_numpy_bridge(self):
        rows = np.arange(1200)[::-1].copy()
        bank = {"clean": torch.arange(1200).view(-1, 1)}
        order = u.balanced.folds(np.arange(1200) % 5)[0][1]
        seen = []

        def reader(x):
            seen.extend(x[:, 0].tolist())
            return x

        with (patch.object(torch.Tensor, "numpy", side_effect=RuntimeError("Numpy is not available")),
              patch.object(torch, "as_tensor", side_effect=RuntimeError("Cannot infer dtype")),
              patch.object(torch.Tensor, "cuda", lambda x: x),
              patch.object(u.q.prior.prev, "source_views", return_value=[]),
              patch.object(u.base.parent, "pack_cache", return_value=[])):
            mask = u.fitting_mask(order)
            u.utility_cache(None, "wisig", bank, rows, None, None, None, reader, 48, mask)
        self.assertEqual(seen, rows[order[:960]].tolist())
        self.assertTrue(set(seen).isdisjoint(rows[order[960:]].tolist()))

    def test_resume_is_exact_and_rejects_other_side_or_incomplete_steps(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(torch.nn.Module, "cuda", lambda x: x):
            project = Path(folder)
            parent = project/"runs"/u.FROZEN_RUN
            out = parent/"wisig"
            out.mkdir(parents=True)
            (parent/"CODE_COMMIT").write_text(u.FROZEN_COMMIT)
            lines = [f"{u.TAG}_BRANCH wisig {k} {u.STEPS} -1 2 3\n" for k in u.BRANCHES]
            nets = torch.nn.ModuleDict({k:u.LocalUpdate() for k in u.BRANCHES})
            saved = dict(side="wisig", seed=u.SEED, steps=u.STEPS, state=nets.state_dict())
            (out/"source-u.log").write_text("".join(lines))
            torch.save(saved, out/"local.pt")
            restored, _ = u.load_frozen(project, "wisig")
            self.assertFalse(restored.training or any(p.requires_grad for p in restored.parameters()))
            torch.testing.assert_close(restored.state_dict(), saved["state"], atol=0, rtol=0)
            for change in (dict(side="lora"), dict(steps=u.STEPS-1), dict(seed=u.SEED-1)):
                torch.save({**saved, **change}, out/"local.pt")
                with self.assertRaisesRegex(ValueError, "Incompatible"):
                    u.load_frozen(project, "wisig")
            torch.save(saved, out/"local.pt")
            (out/"source-u.log").write_text(lines[0])
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                u.load_frozen(project, "wisig")
