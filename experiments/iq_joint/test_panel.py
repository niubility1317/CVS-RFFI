import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from bindings import VIEWS, save, SPLITS
from panel import positions, panel_indices, PANEL
from score import validate
from screen import differential_loss, model


class ScreenTests(unittest.TestCase):
    def test_block_membership(self):
        selected = panel_indices("wisig",SPLITS)
        self.assertEqual(len(selected),33600)
        np.testing.assert_array_equal(selected//5,np.arange(33600))
        for j in range(15):
            ids = positions("lora",j,2000)
            original = np.random.default_rng([392005,1,j]).permutation(2000)
            np.testing.assert_array_equal(np.sort(original[ids]//5),np.arange(400))
        self.assertFalse(np.array_equal(positions("lora",0,2000),positions("lora",1,2000)))

    def test_incomplete_and_wrong_order_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            save(folder/"complete.json",dict(truth_read=False,side="lora",arm="H1",
                 modes=["raw","restored"],views=list(VIEWS),panel=PANEL))
            data = {"r__"+v:np.zeros((400,3)) for v in VIEWS}
            data["r__ids"] = positions("lora",0,2000)
            def check():
                np.savez(folder/"predictions.npz",**data)
                return validate(folder,"lora","H1",{"r":2000})
            self.assertEqual(check()[0].shape,(7,400,3))
            data["r__ids"] = data["r__ids"][::-1]
            with self.assertRaises(ValueError):
                check()
            data["r__ids"] = data["r__ids"][::-1]
            data["r__clean"] = np.zeros((2000,3))
            with self.assertRaises(ValueError):
                check()
            del data["r__clean"]
            with self.assertRaises(KeyError):
                check()

    def test_preserving_cross_packet_information(self):
        x = torch.randn(8,12).repeat_interleave(2,0)
        self.assertLess(float(differential_loss(x,x)),1e-8)
        self.assertGreater(float(differential_loss(x.roll(8,0),x)),.1)
        noisy = (x+.1*torch.randn_like(x)).requires_grad_()
        differential_loss(noisy,x).backward()
        self.assertTrue(torch.isfinite(noisy.grad).all())
        self.assertGreater(noisy.grad.abs().sum(),0.)
        self.assertEqual([sum(p.numel() for p in model(a).parameters()) for a in ("H1","H2","H3")],
                         [1986497,396277,1986497])
