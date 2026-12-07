"""Same-weight source diagnostic for the two learned right-hand-side doses."""

import numpy as np
import torch

from .observation_gain import rms


DOSES = {
    "quarter_both": (.25, .25),
    "full_both": (1., 1.),
    "quarter_first": (.25, 1.),
    "quarter_second": (1., .25),
    "quarter_first_learned_second": (.25, None),
    "learned_first_quarter_second": (None, .25),
}
PARENT_READOUTS = {"quarter_both": "joint_dose_quarter", "full_both": "joint_dose_full"}
MODES = ("raw", "learned", "off", *DOSES)
CONTRASTS = (
    ("quarter_first", "full_both"), ("quarter_second", "full_both"),
    ("quarter_both", "quarter_first"), ("quarter_both", "quarter_second"),
    ("quarter_first", "quarter_second"),
    ("quarter_first_learned_second", "learned"), ("learned_first_quarter_second", "learned"),
    ("learned_first_quarter_second", "quarter_first_learned_second"),
    ("quarter_both", "learned"), ("full_both", "learned"), ("learned", "raw"),
    ("quarter_first", "strongest"), ("quarter_second", "strongest"),
    ("quarter_first_learned_second", "strongest"), ("learned_first_quarter_second", "strongest"),
    ("learned_first_quarter_second", "primary_control"), ("learned_first_quarter_second", "other_control"),
)


def interaction(hits):
    """Extra effect of reducing both stages beyond the fixed single-stage effects."""
    return (hits["quarter_both"].astype(np.int8) - hits["quarter_first"]
            - hits["quarter_second"] + hits["full_both"])


def readouts(model, received, _unused, _reference):
    """Recompute the complete second solve from each actual first-stage state."""
    results = {"learned": model._restore(received, capture=True)}
    results.update({
        name: model._restore(received, fixed_joint_dose=doses, capture=True)
        for name, doses in DOSES.items()
    })
    expected_first = (
        ("full_both", "quarter_second"),
        ("quarter_both", "quarter_first"),
        ("quarter_both", "quarter_first_learned_second"),
        ("learned", "learned_first_quarter_second"),
    )
    for first, second in expected_first:
        if not torch.equal(results[first].stages[0].trajectory[-1], results[second].stages[0].trajectory[-1]):
            raise ValueError("A stage-two intervention altered the matched stage-one state")

    scale = rms(received).flatten()

    def relative_rms(wave):
        return (wave.abs().square().mean(-1).sqrt() / scale).tolist()

    stats = {}
    for branch, result in results.items():
        previous = result.coarse
        for i, item in enumerate(result.stages, 1):
            innovation, _, state = item.trajectory
            stem = f"{branch}_stage{i}"
            stats[f"{stem}_alpha"] = item.joint_dose.flatten().tolist()
            stats[f"{stem}_innovation_rms"] = relative_rms(innovation)
            stats[f"{stem}_delivered_update_rms"] = relative_rms(state - previous)
            previous = state

    off = model._restore(received, solve_gain_mode="off").restored
    return [received, results["learned"].restored, off, *(results[name].restored for name in DOSES)], stats
