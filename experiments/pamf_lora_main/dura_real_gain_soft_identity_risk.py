"""Weight source practical excess by soft identity within acquisition sessions."""

import math

import torch

from experiments.pamf_lora_main import dura_real_gain_source_session_risk as session


MAX_IDENTITY_MULTIPLIER = 2.
MASS_SHRINKAGE = 1.


class SoftIdentitySessionRisk:
    def __init__(self, groups, identities, device):
        self.sessions = session.SessionRisk(groups, device)
        self.mass = torch.zeros(groups, identities, device=device)
        self.excess_mass = torch.zeros_like(self.mass)

    @torch.no_grad()
    def identity_weights(self, groups, probabilities):
        totals = self.mass.sum(1, keepdim=True)
        average = self.excess_mass.sum(1, keepdim=True) / totals.clamp_min(1e-8)
        shrinkage = MASS_SHRINKAGE * totals / self.mass.shape[1]
        deviation = (self.excess_mass - self.mass * average) / (self.mass + shrinkage).clamp_min(1e-8)
        limit = math.log(MAX_IDENTITY_MULTIPLIER)
        multipliers = (deviation / session.TEMPERATURE).clamp(-limit, limit).exp()
        unscaled = (probabilities * multipliers.index_select(0, groups)).sum(-1)
        weight_sums = torch.zeros_like(self.sessions.mean).index_add_(0, groups, unscaled)
        counts = torch.zeros_like(self.sessions.mean).index_add_(0, groups, torch.ones_like(unscaled))
        average_weight = weight_sums / counts.clamp_min(1.)
        return unscaled / average_weight.index_select(0, groups).clamp_min(1e-8)

    def loss(self, practical, keep, groups, probabilities):
        weights = self.identity_weights(groups, probabilities)
        result = self.sessions.loss(practical * weights + keep, groups)
        with torch.no_grad():
            mass = torch.zeros_like(self.mass).index_add_(0, groups, probabilities)
            excess = practical.detach().clamp(-2., 2.)[:, None] * probabilities
            excess_mass = torch.zeros_like(self.excess_mass).index_add_(0, groups, excess)
            self.mass.lerp_(mass, session.EMA_RATE)
            self.excess_mass.lerp_(excess_mass, session.EMA_RATE)
        return result


def training_readout(teacher, clean, probe, proof, *, smoke):
    del probe
    per_session = 1 if smoke else proof['source_per_session']
    weights = SoftIdentitySessionRisk(proof['source_sessions'], 10 if proof['dataset'] == 'lora' else 6, clean.device)
    steps = 0

    def compare(wave, scores, clean_logits, old_iq, old_scores, rows):
        nonlocal steps
        groups = rows // per_session
        probabilities = clean_logits.detach().softmax(-1)
        practical, keep = session.excess_terms(scores, clean_logits, old_scores)
        regret = weights.loss(practical, keep, groups, probabilities)
        original = session.stage.objective(wave, scores, clean_logits, old_iq, old_scores, index=0)
        steps += 1
        if steps == 1 or steps % 200 == 0:
            print('SOURCE_SOFT_IDENTITY_EXCESS', steps, weights.sessions.mean.tolist(), flush=True)
        if not smoke and steps == proof['steps']:
            proof['final_source_session_excess_ema'] = weights.sessions.mean.tolist()
            proof['final_source_soft_identity_mass_ema'] = weights.mass.tolist()
            proof['final_source_soft_identity_excess_mass_ema'] = weights.excess_mass.tolist()
        return original + session.LOSS_WEIGHT * regret

    return teacher, compare
