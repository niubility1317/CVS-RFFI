import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
import bindings as b
import dispatch
from paired_noise import PairedNoise, paired_loss, LocalNoise, ARMS
from predict import modes


class PairedTests(unittest.TestCase):
    def test_noise_power_and_packet_boundary(self):
        torch.set_num_threads(2)
        x = torch.randn(2, 256, dtype=torch.complex64)
        mask = LocalNoise()
        ones = [torch.ones_like(mask.spectrum(x, n).real) for n in mask.windows]
        self.assertEqual(mask.supervision(ones, x, torch.zeros_like(x)).item(), 0.)
        self.assertEqual(mask.supervision([v * 0 for v in ones], x, x).item(), 0.)
        clean = PairedNoise("T4").eval()
        with torch.no_grad():
            torch.testing.assert_close(clean(x, omit="noise"), clean.base(x))
            torch.testing.assert_close(clean(x)[:1], clean(x[:1]), atol=2e-5, rtol=2e-4)
            with self.assertRaises(TypeError):
                clean(x, x)

    def test_native_training(self):
        torch.set_num_threads(2)
        class Reader(nn.Module):
            def forward(self, x):
                v = x[:, :10].flatten(1)
                return v[:, :10], v
        for n in (256, 8192):
            x = torch.randn(4, n, dtype=torch.complex64)
            y = x + .3 * torch.randn_like(x)
            for arm in ARMS:
                self.assertEqual(modes(arm), ["raw", "restored"])
                model = PairedNoise(arm)
                loss, keep = paired_loss(model, arm, Reader(), torch.view_as_real,
                                         x, y, x, torch.tensor([0, 1, 0, 1]), "lora")
                self.assertEqual(keep.shape, (4,))
                loss.backward()
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()
                                    for p in model.parameters()))
                if model.noise is not None:
                    self.assertGreater(model.noise.map[-1].weight.grad.abs().sum().item(), 0.)

    def test_noise_queue(self):
        self.check_queue("noise", ARMS)

    def test_repeat_queue(self):
        from repeat_fusion import ARMS as repeat_arms
        self.check_queue("repeat", repeat_arms)

    def test_aperture_queue(self):
        from aperture import ARMS as aperture_arms
        self.check_queue("aperture", aperture_arms)

    def test_conditional_queue(self):
        from conditional import ARMS as conditional_arms
        self.check_queue("conditional", conditional_arms)

    def test_dual_queue(self):
        from dual import ARMS as dual_arms
        self.check_queue("dual", dual_arms)

    def test_replication_queue(self):
        from replication import ARMS as replicas
        self.check_queue("replication", replicas)

    def test_intervention_queue(self):
        from intervention import ARMS as intervention_arms
        self.check_queue("intervention", intervention_arms)

    def test_recovery_queue(self):
        from recovery import ARMS as recovery_arms
        self.check_queue("recovery", recovery_arms)

    def test_spectral_queue(self):
        from spectral import ARMS as spectral_arms
        self.check_queue("spectral", spectral_arms)

    def test_paired_spectral_queue(self):
        from paired_spectral import ARMS as replica_arms
        self.check_queue("paired_spectral", replica_arms)

    def test_profile_queue(self):
        from profile_spectrum import ARMS as profiles
        self.check_queue("profile_spectrum", profiles)

    def test_many_queue(self):
        from many import ARMS as many_arms
        self.check_queue("many",many_arms)

    def test_screen_queue(self):
        from screen import ARMS as quick
        self.check_queue("screen",quick)

    def test_grid_seeds_queue(self):
        from grid_seeds import ARMS as grids
        self.check_queue("grid_seeds",grids)

    def test_stagewise_queue(self):
        from stagewise import ARMS as stages
        self.check_queue("stagewise",stages)

    def test_graph_fit_queue(self):
        from graph_fit import ARMS as graphs
        self.check_queue("graph_fit",graphs)

    def test_calibration_queue(self):
        from calibration import ARMS as calibrations
        self.check_queue("calibration",calibrations)

    def test_guided_queue(self):
        from guided_cal import ARMS as guided
        self.check_queue("guided_cal",guided)

    def test_local_grid_queue(self):
        from local_grid import ARMS as grid
        self.check_queue("local_grid",grid)

    def test_medium_queue(self):
        from medium import ARMS as med
        self.check_queue("medium",med)

    def test_paired_medium_queue(self):
        from paired_medium import ARMS as med
        self.check_queue("paired_medium",med)

    def check_queue(self, mode, arms):
        calls = []
        class Process:
            pid = 100
            def poll(self):
                return 0
        def launch(cmd, **kwargs):
            self.assertEqual(cmd[2], mode + "_run.py")
            job = cmd[3:]
            calls.append(job)
            if mode == "replication" and job[0] == "train" and not job[2].endswith("0"):
                self.assertIn(["train", job[1], job[2][:2]+"0"], calls[:-1])
            if mode=="many" and job[0]=="train" and job[2] in ("N2","N4","N5"):
                self.assertIn(["expand",job[1]],calls[:-1])
            if mode=="stagewise" and job[0]=="train" and job[2] in ("G2","G3","G4"):
                self.assertIn(["train",job[1],"G0"],calls[:-1])
            if job[0]=="expand":
                (Path(kwargs["stdout"].name).parents[1]/job[1]/"many.json").touch()
            elif job[0] == "smoke":
                kwargs["stdout"].write(b"REAL_CHECKPOINT_NO_QUERY_PASS")
            else:
                d = Path(kwargs["stdout"].name).parents[1] / job[1] / job[2]
                (d / {"train":"frozen.json", "predict":"complete.json", "score":"metrics.json"}[job[0]]).touch()
            return Process()
        with tempfile.TemporaryDirectory() as tmp, patch.object(dispatch, "ROOT", Path(tmp)/"previous"), \
                patch.object(dispatch, "available", return_value=list(range(8))), \
                patch.object(dispatch.subprocess, "Popen", launch), patch.object(dispatch.time, "sleep"):
            dispatch.schedule(mode)
            for side in b.SIDES:
                for arm in arms:
                    self.assertEqual([x[0] for x in calls if x[1:] == [side, arm]],
                                     (["predict"] if mode in ("calibration","local_grid") else ["train","predict"])
                                     + (["score"] if side == "wisig" else []))
