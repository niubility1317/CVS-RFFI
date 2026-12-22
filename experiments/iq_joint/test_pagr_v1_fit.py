"""Fixed-path replay checks. No training data or target queries."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import pagr_v1_fit as p


class SelectedFit(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.ids = np.arange(2800, 2800 + 8 * 825).reshape(8, 5, 165)

    def test_duplicate_and_cross_role(self):
        p._check_ids("lora", self.ids)
        for index in (2799, 2801, 28000):
            bad = self.ids.copy()
            bad[0, 0, 0] = index
            with self.assertRaises(ValueError):
                p._check_ids("lora", bad)

    def test_cache_identity_and_order(self):
        s = p.student
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "lora").mkdir()
            name = root / "lora/paired0.pt"
            ids = s.bank.packet_ids(0, self.ids)
            meta = dict(side="lora", shard=0, teacher=s.signature("lora", "BLR22")["parent"], ids=ids)
            torch.save(meta, name)
            actual = s.source("lora", 0, self.ids, root=root)
            torch.testing.assert_close(actual["ids"], ids)
            del actual  # Release the mapped shard before replacing the test fixture on Windows.
            for bad in (dict(ids=ids.flip(0)), dict(teacher="other"), dict(side="wisig")):
                torch.save(dict(meta, **bad), name)
                with self.assertRaises(ValueError):
                    s.source("lora", 0, self.ids, root=root)

    def test_single_center_and_calibration_use_one_cache(self):
        # Exercise the actual export and metadata on CPU. Replace the GPU jobs
        # and the external data, leaving the fit-to-calibration handoff intact.
        s = p.student
        coeff = torch.randn(4, 76)
        for reuse in (True, False):
            with self.subTest(reuse=reuse), TemporaryDirectory() as temp:
                root = Path(temp)
                expected = s.ROOT if reuse else root

                def fit(side, key, **kwargs):
                    self.assertEqual(key, "BLR22")
                    self.assertEqual(kwargs["source_loader"].keywords["root"], expected)
                    net = s.q.Student(key, p.b.N[side])
                    folder = root / side / key
                    folder.mkdir()
                    p.export(folder / "final.pt", net)
                    p.b.save(folder / "frozen.json",
                             dict(s.signature(side, key), **p.size(net), fit_seconds=1.))

                with (patch.object(s.bank.bank.r.bank, "ids_for", return_value=self.ids),
                      patch.object(s, "extract") as extract,
                      patch.object(s.bank, "fit", side_effect=fit) as train,
                      patch.object(torch.nn.Module, "cuda", lambda net: net),
                      patch.object(p.calibration, "source_batches") as loader,
                      patch.object(p.gains, "fit", return_value=(coeff, 62400)) as solve):
                    dest = p.fit_selected("lora", root, reuse_cache=reuse)
                    self.assertEqual(extract.call_count, 0 if reuse else 16)
                    train.assert_called_once()
                    solve.assert_called_once()
                    self.assertIs(loader.call_args.kwargs["source_loader"],
                                  train.call_args.kwargs["source_loader"])
                    with self.assertRaises(FileExistsError):
                        p.fit_selected("lora", root, reuse_cache=reuse)
                self.assertEqual({d.name for d in dest.parent.iterdir()}, {"BLR22", "BAG42"})
                net = p.load(dest / "final.pt", p.gains.Adaptive("BAG42", 8192))
                torch.testing.assert_close(net.adjust.weight, coeff[:, :-1])
                torch.testing.assert_close(net.adjust.bias, coeff[:, -1])
                meta = p.b.read(dest / "frozen.json")
                self.assertEqual(meta["frozen_fit"], str(root / "lora/BLR22/final.pt"))
                self.assertEqual(meta["recipe"], ["BLR22", 1., 1.4, .5])
