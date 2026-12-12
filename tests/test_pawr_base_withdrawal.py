from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_base_withdrawal as b


class NoBaseReplayTests(TestCase):
    def test_foreign_weights_rejected_before_operator_loading(self):
        for spec in b.PARENTS.values():
            with TemporaryDirectory() as tmp:
                folder = Path(tmp) / "runs" / spec[0]
                (folder / "lora").mkdir(parents=True)
                (folder / "CODE_COMMIT").write_text(spec[1])
                torch.save(dict(side="wisig", seed=b.d.SEED, parent=b.d.PARENT, steps=1500,
                                train=1800, arms=b.d.ARMS), folder / "lora/dose.pt")
                with self.assertRaisesRegex(ValueError, "Unexpected side"):
                    b.load(Path(tmp), "lora", spec)

    def test_removal_keeps_phase_and_window_dose(self):
        for length in (256, 8192):
            ref = torch.randn(4, length, dtype=torch.complex64)
            parts = b.d.window(torch.randn(4, 4, length, dtype=ref.dtype)).transpose(1, 2)
            _, x, y, phase = parts.unbind(2)
            full = x+y+phase
            steps = torch.stack((full, y+phase, x+phase), 1)
            waves, missing, _ = b.interventions(parts, steps, (ref, -ref), ref)
            result = dict(zip(b.ACTIONS, waves.unbind(1), strict=True))
            self.assertFalse(missing.any())
            for arm, remaining in (("d", y), ("g", x)):
                torch.testing.assert_close(result["natural_"+arm], ref+(remaining+phase).flatten(1))
                torch.testing.assert_close(b.d.magnitude(b.d.window(result["matched_"+arm]-ref)),
                                           b.d.magnitude(full))
            torch.testing.assert_close(result["endpoint_g"], -ref)
            torch.testing.assert_close(result["no_phase"], ref+(x+y).flatten(1))
            torch.testing.assert_close(result["plus_base"]-result["full"], parts[:, :, 0].flatten(1))

    def test_missing_replay_members_do_not_fall_through_to_simulation(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "runs" / b.PARENTS["time_conditional"][0] / "wisig"
            folder.mkdir(parents=True)
            torch.save(dict(side="wisig", seed=b.a.SEED, group=0, ids=torch.arange(3).flip(0)),
                       folder / "views-0.pt")
            with self.assertRaisesRegex(ValueError, "physical group"):
                next(b.signals(Path(tmp), "wisig", {"physical_u_rows": torch.arange(3)}, torch.arange(3), 0))
