from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import pagr_lcf_single as single
from fit import load


class SingleStage(unittest.TestCase):
    def test_one_fit_and_own_cache(self):
        r = single.direct
        side, n = "lora", 8192
        torch.set_num_threads(2)
        for reuse in (True, False):
            with self.subTest(reuse=reuse), TemporaryDirectory() as folder:
                root = Path(folder)
                cache = r.ROOT if reuse else root
                net = r.q.base.Student("BLR22", n).eval()
                coeff = torch.randn(4, 76)

                def fit(s, center, **kwargs):
                    where = kwargs["root"] / s / center
                    where.mkdir()
                    r.b.save(where / "frozen.json", dict(r.signature(s, center), **r.size(net), fit_seconds=1.))

                with (patch.object(r, "extract") as extract,
                      patch.object(r, "fit", side_effect=fit) as train,
                      patch.object(r, "calibrate", return_value=(net, coeff, 62400, 1.)) as cal):
                    dest = single.fit_single(side, root, reuse_cache=reuse)
                    self.assertEqual(extract.call_count, 0 if reuse else 16)
                    if not reuse:
                        self.assertEqual([c.args[1:] for c in extract.call_args_list],
                                         [("LCF1", i) for i in range(16)])
                    train.assert_called_once_with(side, "C0", root=root, cache=cache)
                    cal.assert_called_once_with(side, "C0", root=root, cache=cache)
                    with self.assertRaises(FileExistsError):
                        single.fit_single(side, root)
                self.assertEqual({p.name for p in dest.parent.iterdir()}, {"PGT2", "C0"})
                model = load(dest / "final.pt",single.edit.EditBalance("PGT2",n))
                torch.testing.assert_close(model.adjust.weight, coeff[:, :-1])
                torch.testing.assert_close(model.adjust.bias, coeff[:, -1])
                meta = r.b.read(dest / "frozen.json")
                self.assertEqual(meta["key"], "PGT2")
                self.assertEqual(meta["recipe"], ["PGD0", 1.04, 1.0, 2.25, 0.25])
                self.assertEqual(meta["parent_key"],"LCF1")
                self.assertEqual(meta["cumulative_steps"],4800)
                self.assertEqual(meta["parameters"],559019)

    def test_reject_other_teachers_before_writing(self):
        with TemporaryDirectory() as folder:
            for key in ("PGE32","PGE64","PGD0"):
                with self.assertRaises(ValueError):
                    single.fit_single("wisig", folder, key=key)
            self.assertFalse(list(Path(folder).iterdir()))
