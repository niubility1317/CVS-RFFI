"""Learn a source-only metric of packet variation that survives Practical propagation."""

from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import write
from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main.dura_real_gain_coordinate_prior import clean_training_loss, source_phase, wave_risk
from experiments.pamf_lora_main.dura_real_gain_coupled_solve import Observation
from experiments.pamf_lora_main.dura_real_gain_fingerprint_support import native_aperture, recognition_input, signature
from experiments.pamf_lora_main.dura_real_gain_spectral_likelihood import SOURCE_PRECISION_WEIGHT, source_precision


RANK = 24
RIDGE = .05
SCALE_FLOOR = .05
STAGE_WEIGHTS = (.05, .08, .16)
REGRET_WEIGHT = .60
ANCHOR_WEIGHT = .15
CLEAN_WEIGHT = .20


def stable_projection(clean, left, right, *, sessions, rank=RANK):
    """Find directions of within-session clean variation relative to paired channel error."""
    grouped = clean.double().unflatten(0, (sessions, -1))
    centered = (grouped - grouped.mean(1, keepdim=True)).flatten(0, 1)
    scale = centered.square().mean(0).sqrt().clamp_min(SCALE_FLOOR)
    signal = centered / scale
    paired = torch.cat((left - clean, right - clean)).double() / scale
    clean_cov = signal.T @ signal / len(signal)
    nuisance_cov = paired.T @ paired / len(paired)
    noise_energy, rotation = torch.linalg.eigh(nuisance_cov + RIDGE * torch.eye(len(scale), dtype=scale.dtype, device=scale.device))
    whitening = rotation * noise_energy.rsqrt()
    ratios, directions = torch.linalg.eigh(whitening.T @ clean_cov @ whitening)
    basis = whitening @ directions[:, -rank:]
    # Unit clean variance for usable modes, with a floor for near-null directions.
    basis = basis / ratios[-rank:].clamp_min(RIDGE).sqrt()
    return (basis / scale[:, None]).float(), ratios[-rank:].flip(0)


@torch.no_grad()
def summarize_source(waves, aperture, center, device, batch):
    frames = []
    for start in range(0, len(waves[0]), batch):
        iq = torch.cat(tuple(w[start:start + batch] for w in waves)).to(device)
        view = recognition_input(iq, aperture=aperture, center=center)
        frames.append(signature(view, center).cpu().unflatten(0, (3, -1)))
    return torch.cat(frames, dim=1).unbind(0)


def feature_risk(delta, projection):
    change = delta @ projection
    return F.smooth_l1_loss(change, torch.zeros_like(change), reduction='none').mean(1)


def training_loss(model, obs, clean, *, aperture, center, projection):
    count = len(clean)
    prior = model.real_prior
    practical = Observation(*(value[:2 * count] for value in obs))
    action = Action(practical.kernel, practical.main, practical.image)
    stages, precision = prior(practical, action, use_gain=True)
    target = clean.repeat(2, 1) / practical.scale
    if prior.groups > 1:
        rotation = source_phase(target, practical.anchor, prior.groups)
        target = (target.unflatten(-1, (prior.groups, -1)) * rotation).flatten(1)
    native = sum(weight * wave_risk(stage, target)
                 for weight, stage in zip(STAGE_WEIGHTS, stages, strict=True))
    psd = F.smooth_l1_loss(precision, source_precision(practical.received, action(target)))

    def features(wave):
        return signature(recognition_input(wave, aperture=aperture, center=center), center)

    with torch.no_grad():
        clean_features = features(clean)
        reference = clean_features.repeat(2, 1)
        anchor = features(practical.scale * practical.anchor)
        anchor_risk = feature_risk(anchor - reference, projection)

    recovered = features(practical.scale * stages[-1])
    matching = feature_risk(recovered - reference, projection)
    regret = F.relu(matching - anchor_risk)
    preserve = (recovered - anchor).square().mean(1)
    paired = (native + matching + REGRET_WEIGHT * regret + ANCHOR_WEIGHT * preserve).unflatten(0, (2, count))

    clean_obs = Observation(*(value[2 * count:] for value in obs))
    clean_action = Action(clean_obs.kernel, clean_obs.main, clean_obs.image)
    clean_delta = features(model.clean_solution(clean_obs, clean_action)) - clean_features
    clean_loss = clean_training_loss(model, obs, clean) + CLEAN_WEIGHT * feature_risk(clean_delta, projection).mean()
    return clean_loss, .5 * (paired.mean() + paired.amax(0).mean()) + SOURCE_PRECISION_WEIGHT * psd


def objective_factory(runtime, waves, *, smoke, sessions, device):
    aperture, center = native_aperture(runtime, waves, smoke=smoke)
    clean, left, right = summarize_source(waves, aperture, center, device, 32 if aperture else 256)
    projection, ratios = stable_projection(clean, left, right, sessions=1 if smoke else sessions)
    if not bool(projection.isfinite().all() and ratios.isfinite().all() and ratios[0] > 0):
        raise FloatingPointError('Source clean covariance has no finite, usable projection')
    if not smoke:
        root = Path(runtime['run_root'])
        with (root / 'source-stable-metric.pt').open('xb') as stream:
            torch.save(projection, stream)
        write(root / 'source-stable-metric.json', dict(source_U=len(clean), source_sessions=sessions,
              signature_dimensions=clean.shape[1], rank=projection.shape[1], ridge=RIDGE,
              clean_to_channel_ratios=ratios.tolist()))
    print('SOURCE_STABLE_METRIC', runtime['dataset'], len(clean), list(projection.shape), float(ratios[0]), flush=True)
    return partial(training_loss, aperture=aperture, center=center, projection=projection.to(device))
