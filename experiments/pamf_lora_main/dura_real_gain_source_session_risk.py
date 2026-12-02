"""Protect paired recovery across source acquisition sessions without TX labels."""

import torch

from experiments.pamf_lora_main import dura_real_gain_stage_conditioning_run as stage


EMA_RATE = .08
TEMPERATURE = .25
ROBUST_FRACTION = .65
LOSS_WEIGHT = .75
CLEAN_WEIGHT = 2.


class SessionRisk:
    """Use moving same-session excess risk to weight active source groups."""

    def __init__(self, group_count, device):
        self.mean = torch.zeros(group_count, device=device)

    def loss(self, risk, groups):
        sums = torch.zeros_like(self.mean).scatter_add(0, groups, risk)
        counts = torch.zeros_like(self.mean).scatter_add(0, groups, torch.ones_like(risk))
        present = counts > 0
        current = sums / counts.clamp_min(1.)
        weights = (ROBUST_FRACTION * (self.mean / TEMPERATURE).softmax(0)
                   + (1. - ROBUST_FRACTION) / len(self.mean))
        usable = weights * present
        relative = (usable * current).sum() / usable.sum().clamp_min(1e-8)
        with torch.no_grad():
            next_mean = torch.lerp(self.mean, current.detach().clamp(-2., 2.), EMA_RATE)
            self.mean.copy_(torch.where(present, next_mean, self.mean))
        return relative


def excess_terms(scores, clean_logits, old_scores):
    risk = stage.base.risk
    teacher = clean_logits[None]
    perturbed = risk(teacher, scores[:2, 0]) - risk(teacher, old_scores[:2, 0])
    difficult = .5 * perturbed.mean(0) + .5 * perturbed.amax(0)
    target_clean = risk(clean_logits, scores[2, 0]) - risk(clean_logits, old_scores[2, 0])
    preserve = risk(old_scores[2, 0], scores[2, 0])
    return difficult, CLEAN_WEIGHT * (target_clean + .5 * preserve)


def packet_excess(scores, clean_logits, old_scores):
    difficult, keep = excess_terms(scores, clean_logits, old_scores)
    return difficult + keep


def training_readout(teacher, clean, probe, proof, *, smoke):
    del probe
    per_session = 1 if smoke else proof['source_per_session']
    weights = SessionRisk(proof['source_sessions'], clean.device)
    steps = 0

    def compare(wave, scores, clean_logits, old_iq, old_scores, rows):
        nonlocal steps
        groups = rows // per_session
        regret = weights.loss(packet_excess(scores, clean_logits, old_scores), groups)
        original = stage.objective(wave, scores, clean_logits, old_iq, old_scores, index=0)
        steps += 1
        if steps == 1 or steps % 200 == 0:
            print('SOURCE_SESSION_EXCESS', steps, weights.mean.tolist(), flush=True)
        if not smoke and steps == proof['steps']:
            proof['final_source_session_excess_ema'] = weights.mean.tolist()
        return original + LOSS_WEIGHT * regret

    return teacher, compare
