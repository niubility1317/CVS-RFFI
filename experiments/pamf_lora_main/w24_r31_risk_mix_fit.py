"""Mix three frozen R31 repair directions using source-only exact IQ risk."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read, write

from .full_packet_views import source_role
from .w24_multiscale_phase import cap_chirp_edit
from .w24_observation_anchor_run import (
    BATCH, DEVICE, R31_DIRECTION_RUN, SEED, SOURCE, VIEWS, WIENER_SHAPE_RUN, dura_model,
    exact_shape_parent, source_contract, source_tools,
)
from .w24_observation_exact_fit import PER_RX_VIEW, PRIVATE_PANEL_SEED, exact_panels
from .w24_observation_residual import CHIRP_POINTS, chirp_shape, offband_power
from .w24_r31_context_prior_fit import source_batches
from .w24_r31_direction_fit import ARMS as DIRECTION_ARMS, frozen_direction
from .w24_r31_residual_split_fit import error


ARMS = ('packet', 'window')
NAMESPACE = 'lora-r31-repair-risk-mix-v1'
OBJECTIVE = 'r31_exact_source_risk_convex_mix_v1'
FIT_FILE = 'r31-risk-mix.pt'
STEPS = 2048
WINDOW = 32
FEATURES = 10
METRICS = ('weighted_waveform_error', 'w24_correction_cosine', 'no_edit_weight', 'spatial_weight_variation')


def tiles(wave):
    return wave.unflatten(-1, (-1, CHIRP_POINTS)).unflatten(-1, (-1, WINDOW))


def tile_features(observed, measured, anchor, edits):
    waves = (anchor, observed - anchor, measured - anchor, *edits.unbind(1))
    blocks = tuple(tiles(wave) for wave in waves)
    powers = tuple(block.abs().square().mean(-1) for block in blocks)
    scale = powers[0].mean((1, 2), keepdim=True).clamp_min(1e-6)
    features = [(power / scale).log1p() for power in powers]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        a, b = blocks[3 + i], blocks[3 + j]
        cross = (a.conj() * b).real.mean(-1)
        features.append(cross / (powers[3 + i] * powers[3 + j]).clamp_min(1e-12).sqrt())
    band = (offband_power(observed)[:, None, None] / scale).log1p()
    features.append(band.expand_as(powers[0]))
    return torch.stack(features, dim=-1)


class RiskMix(nn.Module):
    def __init__(self):
        super().__init__()
        core = nn.Sequential(nn.Linear(FEATURES, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(),
                             nn.Linear(32, 1 + len(DIRECTION_ARMS)))
        nn.init.zeros_(core[-1].weight)
        nn.init.zeros_(core[-1].bias)
        with torch.no_grad():
            core[-1].bias[0] = 4.
        self.arms = nn.ModuleDict({key: deepcopy(core) for key in ARMS})

    def mix(self, features, edits, anchor, removed, active, arm):
        logits = self.arms[arm](features)
        if arm == 'packet':
            weights = logits.mean((1, 2), keepdim=True).softmax(-1)
            edit = (edits * weights[:, 0, 0, 1:, None]).sum(1)
        else:
            weights = logits.softmax(-1)
            grid = weights.flatten(0, 1).transpose(1, 2)
            grid = F.interpolate(grid, size=CHIRP_POINTS, mode='linear', align_corners=False)
            grid = grid.unflatten(0, anchor.unflatten(-1, (-1, CHIRP_POINTS)).shape[:2])
            coefficients = grid.transpose(1, 2).flatten(-2)
            edit = (edits * coefficients[:, 1:]).sum(1)
        bounded = cap_chirp_edit(chirp_shape(edit, anchor), removed)
        return torch.where(active[:, None], anchor + bounded, anchor), weights


class FrozenMix(nn.Module):
    def __init__(self, directions, mix):
        super().__init__()
        self.directions = directions
        self.mixer = mix

    def forward(self, *terms):
        observed, measured, anchor, removed, active = terms
        controls = self.directions(*terms)
        edits = torch.stack([wave - anchor for wave in controls], dim=1)
        features = tile_features(observed, measured, anchor, edits)
        extra = tuple(self.mixer.mix(features, edits, anchor, removed, active, arm)[0] for arm in ARMS)
        return (*controls, *extra)


@torch.no_grad()
def examples(terms, reference, directions):
    observed, measured, anchor, removed, active = terms
    edits = torch.stack([wave - anchor for wave in directions(*terms)], dim=1)
    features = tile_features(observed, measured, anchor, edits)
    return features, edits, anchor, removed, active, reference


def risk(frontend, anchor, estimate, reference):
    denominator = error(frontend, anchor, reference).clamp_min(1e-5)
    return (error(frontend, estimate, reference) / denominator).mean()


def summarize(frontend, mixer, example):
    features, edits, anchor, removed, active, reference = example
    mixed = [mixer.mix(features, edits, anchor, removed, active, arm) for arm in ARMS]
    shared = torch.ones_like(anchor.real[:, 0])
    empty = torch.zeros_like(shared)
    modes = [(anchor, shared, empty), *((anchor + edit, empty, empty) for edit in edits.unbind(1))]
    modes.extend((wave, weights[..., 0].mean((1, 2)), weights.std((1, 2), unbiased=False).mean(-1))
                 for wave, weights in mixed)
    target = frontend.aperture(reference - anchor).flatten(1)
    rows = []
    for wave, no_edit, variation in modes:
        edit = frontend.aperture(wave - anchor).flatten(1)
        cosine = (edit.conj() * target).real.sum(-1) / (edit.norm(dim=-1) * target.norm(dim=-1)).clamp_min(1e-12)
        rows.append(torch.stack((error(frontend, wave, reference), cosine, no_edit, variation), dim=-1))
    return torch.stack(rows, dim=1)


def source_panels(receivers):
    rows, retained, _ = exact_panels(receivers, private=True, expand_private=True)
    old, fresh = np.split(rows.reshape(len(VIEWS), len(SOURCE), -1), [PER_RX_VIEW], axis=-1)
    if old.shape != fresh.shape or np.intersect1d(old, fresh).size or np.intersect1d(fresh, retained).size:
        raise ValueError('R31 mixture needs new U packets outside R88 fitting and held-out packets')
    return fresh.reshape(len(VIEWS), -1), retained


def load_directions(rt, contract):
    root = Path(rt['run_root'])
    parent = Path(rt['direction_root'])
    if parent != root.parent / R31_DIRECTION_RUN:
        raise ValueError('R31 mixture requires the registered complete R88 direction family')
    return frozen_direction(dict(rt, run_root=str(parent)), contract)


def fit(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    contract = source_contract(source)
    data, receivers, ids, _ = source_role(source, contract, 'U_s')
    head, threshold = exact_shape_parent(rt, contract)
    head.requires_grad_(False)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    frontend, _ = source_tools(rt, DEVICE)
    frontend.requires_grad_(False)
    directions = load_directions(rt, contract)
    panels, heldout = source_panels(receivers)
    torch.manual_seed(SEED)
    mixer = RiskMix().to(DEVICE)
    batches = partial(source_batches, dura, head, threshold, data, ids, receivers, namespace=NAMESPACE)
    cached = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        example = next(batches(VIEWS[-1], panels[-1, :BATCH], pool))
        features, edits, anchor, removed, active, reference = examples(*example, directions)
        if not active.any():
            raise ValueError('R31 mixing smoke needs an active low-urban source packet')
        for arm in ARMS:
            proposal, weight = mixer.mix(features, edits, anchor, removed, active, arm)
            bypass, _ = mixer.mix(features, edits, anchor, removed, torch.zeros_like(active), arm)
            gradient, = torch.autograd.grad(risk(frontend, anchor, proposal, reference), (mixer.arms[arm][-1].weight,))
            if (not torch.equal(bypass, anchor) or not gradient.isfinite().all() or not gradient.abs().any()
                    or not torch.allclose(weight.sum(-1), torch.ones_like(weight[..., 0]))):
                raise ValueError(f'R31 mixing smoke failed convex weights, gradient or bypass for {arm}')
        write(root / 'smoke.json', dict(status='PASS', source_role='U_s', R31_bypass=True,
              convex_weights=True, real_source_gradients=True, F_reads=0, target_reads=0))
        print('R31_RISK_MIX_SMOKE PASS', flush=True)
        for scene, rows in zip(VIEWS, panels, strict=True):
            items = [tuple(value.cpu() for value in examples(terms, reference, directions))
                     for terms, reference in batches(scene, rows, pool)]
            cached.append(tuple(torch.cat(column) for column in zip(*items, strict=True)))
            print('R31_RISK_MIX_CACHE', scene, len(rows), flush=True)

    rng = np.random.default_rng(PRIVATE_PANEL_SEED + 89)
    optimizers = {name: torch.optim.AdamW(arm.parameters(), lr=3e-4, weight_decay=1e-4)
                  for name, arm in mixer.arms.items()}
    for step in range(1, STEPS + 1):
        cache = cached[(step - 1) % len(VIEWS)]
        index = torch.tensor(rng.choice(len(cache[0]), BATCH, replace=False).tolist(), dtype=torch.long)
        *features, reference = (value[index].to(DEVICE) for value in cache)
        anchor = features[2]
        values = {}
        for arm, optimizer in optimizers.items():
            optimizer.zero_grad(set_to_none=True)
            proposal, _ = mixer.mix(*features, arm)
            objective = risk(frontend, anchor, proposal, reference)
            objective.backward()
            nn.utils.clip_grad_norm_(mixer.arms[arm].parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            values[arm] = float(objective.detach())
        if step <= 2 or step % 512 == 0:
            print('R31_RISK_MIX_UPDATE', step, values, flush=True)
    del cached
    with (root / FIT_FILE).open('xb') as stream:
        torch.save(mixer.state_dict(), stream)
    mixer.eval().requires_grad_(False)
    evidence = {}
    with torch.no_grad(), ThreadPoolExecutor(max_workers=6) as pool:
        for scene in (VIEWS[0], VIEWS[1], VIEWS[-1]):
            items = [summarize(frontend, mixer, examples(terms, reference, directions)).cpu()
                     for terms, reference in batches(scene, heldout, pool)]
            rows = torch.cat(items)
            if not rows.isfinite().all():
                raise ValueError('Nonfinite source U R31 mixture holdout')
            evidence[scene] = dict(n=len(rows), mean=rows.mean(0).tolist())
    write(root / 'source-u-holdout.json', dict(metrics=list(METRICS), modes=['r31', *DIRECTION_ARMS, *ARMS],
          by_scene=evidence, target_reads=0))
    write(root / 'fit.json', dict(status='SOURCE_FROZEN', source_role='U_s', objective=OBJECTIVE,
          source_contract=contract['protocol'], parent=R31_DIRECTION_RUN, seed=SEED, steps=STEPS,
          physical_packets=panels.size, heldout_packets=len(heldout), arms=list(ARMS),
          parameters_per_arm=sum(p.numel() for p in mixer.arms['packet'].parameters()),
          frozen_direction_parameters=sum(p.numel() for p in directions.parameters()),
          F_reads=0, TX_reads=0, V_reads=0, target_reads=0))


def frozen_risk_mix(rt, contract):
    root = Path(rt['run_root'])
    directions = load_directions(rt, contract)
    stamp, smoke = (read(root / key) for key in ('fit.json', 'smoke.json'))
    fields = ('status', 'source_role', 'objective', 'source_contract', 'parent', 'seed', 'steps', 'arms')
    expected = ('SOURCE_FROZEN', 'U_s', OBJECTIVE, contract['protocol'], R31_DIRECTION_RUN, SEED, STEPS, list(ARMS))
    if (tuple(stamp[key] for key in fields) != expected or smoke['status'] != 'PASS'
            or not all(smoke[key] for key in ('R31_bypass', 'convex_weights', 'real_source_gradients'))
            or any(stamp[key] for key in ('F_reads', 'TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Incomplete or contaminated R31 risk mixture')
    mixer = RiskMix().to(DEVICE)
    mixer.load_state_dict(torch.load(root / FIT_FILE, map_location=DEVICE, weights_only=True))
    return FrozenMix(directions, mixer).eval().requires_grad_(False)
