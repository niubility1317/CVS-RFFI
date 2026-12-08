"""Fit matched aperture residuals with and without the prior repair span."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write

from .full_packet_views import source_role
from .w24_observation_anchor_run import (
    BATCH, DEVICE, R31_RISK_MIX_RUN, SEED, VIEWS, dura_model, exact_shape_parent,
    source_contract, source_tools,
)
from .w24_observation_exact_fit import PRIVATE_PANEL_SEED, exact_panels
from .w24_r31_aperture_complement import ARMS, ApertureHeads, ApertureLift, FrozenComplement, drop_span, native_edit, shape_inputs
from .w24_r31_context_prior_fit import source_batches
from .w24_r31_risk_mix_fit import frozen_risk_mix


STEPS = 2560
NAMESPACE = 'lora-r31-aperture-complement-v1'
OBJECTIVE = 'r31_lifted_w24_direction_complement_v1'
FIT_FILE = 'r31-aperture-complement.pt'
METRICS = ('w24_error', 'correction_cosine', 'requested_in_span_fraction', 'realized_in_span_fraction')


def parent_model(rt, contract):
    parent = Path(rt['risk_mix_root'])
    if parent != Path(rt['run_root']).parent / R31_RISK_MIX_RUN:
        raise ValueError('W24 complement needs all registered R89 controls and directions')
    return frozen_risk_mix(dict(rt, run_root=str(parent)), contract)


@torch.no_grad()
def example(aperture, parent, terms, exact, *, start_at_r31=False):
    features, base = shape_inputs(aperture, terms, parent(*terms), start_at_r31=start_at_r31)
    return features, base, terms[3], aperture.aperture(exact)


def prediction(aperture, heads, features, removed, arm):
    request = heads(*features, arm)
    native = native_edit(aperture, request, removed)
    return request, native, aperture.aperture(native)


def power(wave):
    return wave.abs().square().mean((-2, -1))


def risk(base, actual, target):
    scale = power(target - base).clamp_min(1e-5)
    return (power(base + actual - target) / scale).mean()


def span_fraction(wave, axes):
    return power(wave - drop_span(wave, axes)) / power(wave).clamp_min(1e-12)


def diagnostic(aperture, heads, terms, exact, parent, *, start_at_r31=False):
    controls = parent(*terms)
    features, base = shape_inputs(aperture, terms, controls, start_at_r31=start_at_r31)
    target = aperture.aperture(exact)
    r31, r89 = (aperture.aperture(wave) for wave in (terms[2], controls[-1]))
    needed = (target - base).flatten(1)
    zero = torch.zeros_like(power(base))
    metrics = [torch.stack((power(wave-target), zero, zero, zero), dim=-1) for wave in (r31, r89)]
    for arm in ARMS:
        request, _, actual = prediction(aperture, heads, features, terms[3], arm)
        flat = actual.flatten(1)
        cosine = (flat.conj() * needed).real.sum(-1) / (flat.norm(dim=-1) * needed.norm(dim=-1)).clamp_min(1e-12)
        metrics.append(torch.stack((power(base+actual-target), cosine, span_fraction(request, features[-1]),
                                    span_fraction(actual, features[-1])), dim=-1))
    return torch.stack(metrics, dim=1)


def fit(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    contract = source_contract(source)
    data, receivers, ids, _ = source_role(source, contract, 'U_s')
    head, threshold = exact_shape_parent(rt, contract)
    head.requires_grad_(False)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    frontend, _ = source_tools(rt, DEVICE)
    aperture = ApertureLift(frontend).to(DEVICE)
    parent = parent_model(rt, contract)
    start_at_r31 = rt.get('r31_aperture_from_r31', False)
    panels, retained, _ = exact_panels(receivers, private=True)
    torch.manual_seed(SEED)
    heads = ApertureHeads().to(DEVICE)
    batches = partial(source_batches, dura, head, threshold, data, ids, receivers, namespace=NAMESPACE)
    cache = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        terms, exact = next(batches(VIEWS[-1], panels[-1, :BATCH], pool))
        features, base, removed, target = example(aperture, parent, terms, exact, start_at_r31=start_at_r31)
        if (not terms[-1].any() or not torch.allclose(aperture.aperture(terms[0]), frontend.aperture(terms[0]),
                                                    rtol=5e-6, atol=2e-7)):
            raise ValueError('W24 complement requires an active real packet and registered aperture parity')
        for arm in ARMS:
            request, native, actual = prediction(aperture, heads, features, removed, arm)
            gradients, = torch.autograd.grad(risk(base, actual, target), (heads.arms[arm].output.weight,))
            if request.any() or native.any() or not gradients.isfinite().all() or not gradients.abs().any():
                raise ValueError(f'Invalid lifted source gradient or initialization for {arm}')
        write(root / 'smoke.json', dict(status='PASS', source_role='U_s', anchor_zero_edit=True,
              aperture_parity=True, real_source_gradients=True, F_reads=0, target_reads=0))
        print('R31_APERTURE_COMPLEMENT_SMOKE PASS', flush=True)
        for scene, rows in zip(VIEWS, panels, strict=True):
            packed = []
            for terms, exact in batches(scene, rows, pool):
                features, base, removed, target = example(aperture, parent, terms, exact, start_at_r31=start_at_r31)
                packed.append(tuple(value.cpu() for value in (*features, base, removed, target)))
            cache.append(tuple(torch.cat(values) for values in zip(*packed, strict=True)))
            print('R31_APERTURE_COMPLEMENT_CACHE', scene, len(rows), flush=True)

    rng = np.random.default_rng(PRIVATE_PANEL_SEED + 91)
    optimizers = {key: torch.optim.AdamW(arm.parameters(), lr=1e-4, weight_decay=1e-4)
                  for key, arm in heads.arms.items()}
    for step in range(1, STEPS + 1):
        data_columns = cache[(step - 1) % len(VIEWS)]
        index = torch.tensor(rng.choice(len(data_columns[0]), BATCH, replace=False).tolist(), dtype=torch.long)
        *features, base, removed, target = (value[index].to(DEVICE) for value in data_columns)
        step_loss = {}
        for arm, optimizer in optimizers.items():
            optimizer.zero_grad(set_to_none=True)
            _, _, actual = prediction(aperture, heads, features, removed, arm)
            objective = risk(base, actual, target)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(heads.arms[arm].parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            step_loss[arm] = float(objective.detach())
        if step <= 2 or step % 512 == 0:
            print('R31_APERTURE_COMPLEMENT_UPDATE', step, step_loss, flush=True)
    del cache
    with (root / FIT_FILE).open('xb') as stream:
        torch.save(heads.state_dict(), stream)
    heads.eval().requires_grad_(False)
    evidence = {}
    with torch.no_grad(), ThreadPoolExecutor(max_workers=6) as pool:
        for scene in (VIEWS[0], VIEWS[1], VIEWS[-1]):
            samples = [diagnostic(aperture, heads, terms, exact, parent, start_at_r31=start_at_r31).cpu()
                       for terms, exact in batches(scene, retained, pool)]
            rows = torch.cat(samples)
            if not rows.isfinite().all():
                raise ValueError('Nonfinite source U W24 complement metrics')
            evidence[scene] = dict(n=len(rows), mean=rows.mean(0).tolist())
    write(root / 'source-u-holdout.json', dict(metrics=list(METRICS), modes=['r31', 'r89', *ARMS],
          by_scene=evidence, target_reads=0))
    write(root / 'fit.json', dict(status='SOURCE_FROZEN', objective=OBJECTIVE, source_role='U_s',
          source_contract=contract['protocol'], parent=R31_RISK_MIX_RUN, seed=SEED, steps=STEPS,
          physical_packets=panels.size, heldout_packets=len(retained), arms=list(ARMS), start_at_r31=start_at_r31,
          parameters_per_arm=sum(p.numel() for p in heads.arms[ARMS[0]].parameters()),
          F_reads=0, TX_reads=0, V_reads=0, target_reads=0))


def frozen_aperture_complement(rt, contract):
    root = Path(rt['run_root'])
    parent = parent_model(rt, contract)
    stamp, smoke = (read(root / key) for key in ('fit.json', 'smoke.json'))
    fields = ('status', 'source_role', 'objective', 'source_contract', 'parent', 'seed', 'steps', 'arms')
    expected = ('SOURCE_FROZEN', 'U_s', OBJECTIVE, contract['protocol'], R31_RISK_MIX_RUN, SEED, STEPS, list(ARMS))
    start_at_r31 = rt.get('r31_aperture_from_r31', False)
    if (tuple(stamp[key] for key in fields) != expected or smoke['status'] != 'PASS'
            or stamp.get('start_at_r31', False) != start_at_r31
            or not smoke.get('anchor_zero_edit', smoke.get('R89_zero_edit', False))
            or not all(smoke[key] for key in ('aperture_parity', 'real_source_gradients'))
            or any(stamp[key] for key in ('F_reads', 'TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Incomplete or incompatible aperture complement fit')
    frontend, _ = source_tools(rt, DEVICE)
    aperture = ApertureLift(frontend).to(DEVICE)
    heads = ApertureHeads().to(DEVICE)
    heads.load_state_dict(torch.load(root / FIT_FILE, map_location=DEVICE, weights_only=True))
    return FrozenComplement(parent, aperture, heads, start_at_r31=start_at_r31).eval().requires_grad_(False)
