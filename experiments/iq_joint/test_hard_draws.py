import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import hard_draws as h


class HardDraws(unittest.TestCase):
    def test_layout_and_independence(self):
        self.assertEqual(h.SCENES.count("practical_low_suburban"),2)
        self.assertEqual(h.SCENES.count("practical_low_urban"),4)
        self.assertEqual(len(set(h.draw_key(1,2,k) for k in range(6))),6)
        self.assertEqual(h.draw_key(1,2,1),h.draw_key(2,1,1))
        self.assertNotEqual(h.draw_key(1,2,0),h.draw_key(3,4,0))
        groups=np.array([3,3,1,1,3,3,1,1])
        mate,_=h.physical_groups(groups,4)
        np.testing.assert_array_equal(groups[mate],groups)
        self.assertTrue((mate[:4]<4).all())

    def test_wrong_source_or_unfinished_bank(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(h.b,"RUNS",Path(tmp)):
            root=Path(tmp)/h.RUN/"wisig"
            root.mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                h.read_hard("wisig","x",3)
            h.b.save(root/"complete.json",h.metadata("lora","x",3))
            with self.assertRaises(ValueError):
                h.read_hard("wisig","x",3)
