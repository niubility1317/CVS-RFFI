"""Checks that the sign of an intervention and the repeated-gain requirement survive aggregation."""
from unittest import TestCase

from experiments.pamf_lora_main import pawr_field_comparison as compare


class ComparisonTest(TestCase):
    def test_phase_control_keeps_the_anchor_step(self):
        row = {"rows": 30, "center_usage": [0, 30], "variants": {"phase": {"count": 22},
               "phase_other": {"count": 23}}, "phase_matched": [{"delta": 4}, {"delta": -6}]}
        self.assertEqual(compare.marginal(row, "phase", "phase_increment", 1), -1)
        self.assertEqual(compare.marginal(row, "phase", "phase_increment", 0), 4)
        row["center_usage"] = [1, 29]
        with self.assertRaisesRegex(ValueError, "Mixed reference"):
            compare.marginal(row, "phase", "phase_increment", 0)

    def test_alternative_joint_uses_its_own_count(self):
        row = {"variants": {"independent": {"count": 27}, "endpoint_d": {"count": 26},
                            "endpoint_g": {"count": 19}, "recompute_g": {"count": 30}}}
        self.assertEqual(compare.marginal(row, "independent", "whole", 1), 1)
        self.assertEqual(compare.marginal(row, "independent", "whole", 0), 8)
        self.assertEqual(compare.marginal(row, "independent", "independent", 0), -3)

    def test_totals_cannot_hide_reversal_or_missing_intervention(self):
        values = []
        for name in compare.SIDES:
            row = {"domain": name, "study": 1, "output": "example"}
            for ref in ("native", "pawr"):
                row.update({f"{ref}_{scope}": delta for scope, delta in
                            (("disturbed", 5), ("draw1", 2), ("draw2", 2), ("draw3", 1), ("clean", 0))})
            for measure in ("whole", "equal"):
                row.update({f"{measure}_{k}": 1 for k in ("D", "G")})
            values.append(row)
        self.assertTrue(compare.summaries(values)[0]["passes"])
        values[1]["native_draw3"] = -1
        values[1]["native_draw2"] = 4
        self.assertFalse(compare.summaries(values)[0]["passes"])
        values[1]["native_draw3"] = 1
        values[1]["native_draw2"] = 2
        for state in (0, -1, None):
            values[0]["whole_G"] = state
            self.assertFalse(compare.summaries(values)[0]["passes"])

    def test_contradictory_flip_counts_are_rejected(self):
        row = {"native": 3, "variants": {"x": {"count": 5, "native": {"recover": 3, "harm": 0, "delta": 2}}}}
        with self.assertRaisesRegex(ValueError, "contrast"):
            compare.delta(row, "x", "native")
