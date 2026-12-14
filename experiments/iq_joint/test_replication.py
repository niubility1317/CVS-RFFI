import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bindings as b
import refine_run
from predict import modes
from replication import SEEDS, RUN, FAMILY
from replication_run import origin, recipe, run


class ReplicaTests(unittest.TestCase):
    def test_parent_rejects_side_seed_and_reader_mix(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(b, "RUNS", Path(tmp)), \
                patch.object(b, "source_parent", side_effect=lambda s: b.PARENT/s):
            out = b.RUNS/RUN/"lora"/"D20"
            out.mkdir(parents=True)
            meta = dict(side="lora", stage="D20", seed=SEEDS["D2"][0], source=str(b.PARENT/"lora"),
                        steps=6000, initialization="scratch", teacher=True, reader_seed=2026092702,
                        target_reads=0, U_label_reads=0, parent=None)
            b.save(out/"frozen.json", meta)
            self.assertEqual(origin("lora", "D23")[1], out)
            self.assertEqual(refine_run.parent("lora", recipe("D21"))[1], out)
            for wrong in (dict(side="wisig"), dict(reader_seed=2026092701), dict(stage="D10"),
                          dict(seed=SEEDS["D1"][0]), dict(target_reads=1), dict(U_label_reads=1)):
                with patch.object(b, "read", return_value={**meta, **wrong}):
                    with self.assertRaises(ValueError):
                        origin("lora", "D23")

    def test_new_base_and_matched_branches(self):
        for side in b.SIDES:
            for row, arm in FAMILY.items():
                self.assertEqual(modes(row), ["raw","restored"])
                if arm == "S3":
                    with patch("measure_run.train") as fit:
                        run("train", side, row)
                        fit.assert_called_once_with(side, "S3", b.RUNS/RUN/side/row,
                                                    seed=SEEDS[row[:2]][0], stage=row)
                else:
                    c = recipe(row)
                    self.assertEqual(c.model(row).context.arm, arm)
                    self.assertEqual(c.SEED, SEEDS[row[:2]][1])
                    self.assertEqual(c.STEPS, 4000)
        with self.assertRaises(ValueError):
            run("train", "lora", "D24")
