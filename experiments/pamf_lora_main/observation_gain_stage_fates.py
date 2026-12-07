"""Frozen packet decisions from the actual joint equation and its two additive terms."""

import numpy as np
import torch

from .observation_gain import power, rms


MODES = ("raw", "learned", "off", "coarse", "first_prior_latent", "first_prior", "first_solved",
         "second_prior", "first_prior_only", "first_observation_only", "second_prior_only",
         "second_observation_only")
PATH = ("raw", "coarse", "first_solved", "learned")
CONTRASTS = (
    ("coarse", "raw"), ("first_prior", "first_prior_latent"), ("first_prior", "coarse"),
    ("first_solved", "coarse"), ("first_solved", "first_prior"),
    ("first_prior_only", "coarse"), ("first_observation_only", "coarse"),
    ("first_solved", "first_prior_only"), ("first_solved", "first_observation_only"),
    ("second_prior", "first_solved"), ("learned", "first_solved"), ("learned", "second_prior"),
    ("second_prior_only", "first_solved"), ("second_observation_only", "first_solved"),
    ("learned", "second_prior_only"), ("learned", "second_observation_only"), ("learned", "strongest"),
)


def readouts(model, raw, _noiseless, _reference):
    learned = model._restore(raw, capture=True, capture_joint=True)
    off = model._restore(raw, solve_gain_mode="off").restored
    first, second = learned.stages
    scale = rms(raw)
    frame = learned.timing.apply
    observed_output = model.config.get("observation_frame", False)
    if not observed_output:
        raise ValueError("The frozen stage analysis requires the observed output coordinate")

    def delivered(state):
        return frame(state) * scale

    terms, stats = [], {}
    for i, stage in enumerate((first, second), start=1):
        equation = stage.equation
        replayed = equation.solve(equation.prior_rhs + equation.observation_rhs)
        original = stage.trajectory[2] / scale
        torch.testing.assert_close(replayed, original, atol=1e-6, rtol=1e-5)
        prior_only = equation.solve(equation.prior_rhs)
        observation_only = equation.solve(equation.observation_rhs)
        terms.extend((delivered(prior_only), delivered(observation_only)))
        dp = prior_only - equation.state
        dy = observation_only - equation.state
        stats[f"stage_{i}_replay_error_rms_ratio"] = power(replayed - original).sqrt().flatten().tolist()
        stats[f"stage_{i}_prior_edit_rms_ratio"] = power(dp).sqrt().flatten().tolist()
        stats[f"stage_{i}_observation_edit_rms_ratio"] = power(dy).sqrt().flatten().tolist()
        stats[f"stage_{i}_term_cosine"] = (
            (dp.conj() * dy).real.mean(-1) / (power(dp) * power(dy)).sqrt().clamp_min(1e-10).flatten()
        ).tolist()
    # Convert every proposal to the final recognizer frame, with one explicit old-frame witness.
    _, first_prior, first_solved = first.trajectory
    second_prior = second.trajectory[1]
    return [raw, learned.restored, off, frame(learned.coarse), first_prior, frame(first_prior),
            frame(first_solved), frame(second_prior), *terms], stats


def packet_fates(hits, control, mask):
    correct = np.stack([hits[name][mask] for name in PATH])
    expected = control[mask]
    missed = expected & ~correct[-1]
    first_wrong = ~correct & np.logical_and.accumulate(
        np.concatenate((np.ones_like(correct[:1]), correct[:-1])), axis=0)
    counts = [int((missed & stage).sum()) for stage in first_wrong]
    if sum(counts) != int(missed.sum()):
        raise ValueError("Every missed reference-correct packet needs a first wrong readout")
    return dict(
        n=int(mask.sum()), reference_correct=int(expected.sum()),
        missed_reference_correct=int(missed.sum()),
        missed_first_wrong=dict(zip(PATH, counts, strict=True)),
        repaired_reference_wrong=int((correct[-1] & ~expected).sum()),
        recovered_after_error=int((expected & correct[-1] & ~correct[:-1].all(0)).sum()),
    )
