"""Reduce reception-dependent shifts in source practical class margins."""

import torch
from torch.nn import functional as F

from experiments.pamf_lora_main import dura_real_gain_soft_identity_risk as source


SOURCE_RECEIVERS = (1, 3, 4, 6, 8)
SOURCE_DAYS = (1, 2, 3)
ABSOLUTE_WEIGHT = .25
LOSS_WEIGHT = .50
HUBER_BETA = .50


@torch.no_grad()
def receiver_pair_weights(clean_logits, groups):
    preference = clean_logits.softmax(-1)
    match = (preference @ preference.T).square()
    receiver, date = groups // len(SOURCE_DAYS), groups % len(SOURCE_DAYS)
    comparable = (receiver[:, None] != receiver) & (date[:, None] == date)
    return match * comparable


def centered_error(scores, clean_logits):
    shift = scores.mean(0) - clean_logits
    return shift - shift.mean(-1, keepdim=True)


def pair_distance(error):
    separation = error[:, None, :] - error
    return F.smooth_l1_loss(separation, torch.zeros_like(separation),
                            beta=HUBER_BETA, reduction='none').mean(-1)


def receiver_agreement(scores, clean_logits, old_scores, groups):
    """Compare same-day score errors across source receivers using soft classes."""
    clean_logits = clean_logits.detach()
    weights = receiver_pair_weights(clean_logits, groups)
    actual = pair_distance(centered_error(scores, clean_logits))
    anchor = pair_distance(centered_error(old_scores.detach(), clean_logits))
    objective = ABSOLUTE_WEIGHT * actual + (1. - ABSOLUTE_WEIGHT) * (actual - anchor).clamp_min(0.)
    return (weights * objective).sum() / weights.sum().clamp_min(1e-8)


def training_readout(teacher, clean, probe, proof, *, smoke):
    if proof['dataset'] != 'wisig' or proof['source_sessions'] != len(SOURCE_RECEIVERS) * len(SOURCE_DAYS):
        raise ValueError('Expected the registered five WiSig source receivers and three days')
    readout, compare = source.training_readout(teacher, clean, probe, proof, smoke=smoke)
    per_session = 1 if smoke else proof['source_per_session']
    step = 0

    def objective(wave, scores, clean_logits, old_iq, old_scores, rows):
        nonlocal step
        previous = compare(wave, scores, clean_logits, old_iq, old_scores, rows)
        agreement = receiver_agreement(scores[:2, 0], clean_logits, old_scores[:2, 0], rows // per_session)
        step += 1
        if step == 1 or step % 200 == 0:
            print('SOURCE_CROSS_RECEIVER_SCORE_ERROR', step, float(agreement.detach()), flush=True)
        if not smoke and step == proof['steps']:
            proof['final_source_cross_receiver_score_error'] = float(agreement.detach())
        return previous + LOSS_WEIGHT * agreement

    return readout, objective
