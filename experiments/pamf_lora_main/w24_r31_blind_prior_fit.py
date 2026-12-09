"""Fit and freeze a native LoRa prior using masked source simulator pairs."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.cric_dura_comparison.io import read, write
from .full_packet_views import source_role
from .w24_observation_anchor_run import (
    DEVICE, SEED, VIEWS, bind_redraw_simulator, dura_model, exact_shape_parent, source_contract,
)
from .w24_observation_exact_fit import exact_panels
from .w24_observation_residual import CHIRP_POINTS
from .w24_r31_blind_prior import (
    BLIND_MODES, BLIND_OBJECTIVE, CHIRPS, FOLDS, MaskedPacketPrior, prior_objective,
)
from .w24_r31_consensus import packet_mse
from .w24_r31_consensus_fit import nominal_parent
from .w24_r31_native_transfer import native_budget
from .w24_r31_native_transfer_fit import example
from .w24_r31_paired_private_fit import draw_pair, pair_batches


FIT_FILE = 'r31-blind-packet-prior.pt'
STEPS = 4096
FIT_BATCH = 8
HOLDOUT_METRICS = (*(f'{mode}_w24_mse' for mode in BLIND_MODES), 'blind_signal_nmse', 'fused_signal_nmse',
                   'iq_error_to_prior_variance')


def use_cross_chirp(rt):
    return rt['r31_native_transfer'] == 'native_blind_cross_chirp'


def load_nominal(rt, contract):
    return nominal_parent(dict(rt, consensus_parent=rt['blind_prior_parent']), contract)


def stamp_for(rt, contract):
    return dict(objective=BLIND_OBJECTIVE, transfer_arm=rt['r31_native_transfer'],
                source_role='U_s', source_contract=contract['protocol'],
                nominal_parent=Path(rt['blind_prior_parent']).name,
                masks=FOLDS, cross_chirp=use_cross_chirp(rt), views_per_packet=2, seed=SEED,
                training_scenes=list(VIEWS), clean_pair='identity',
                F_reads=0, TX_reads=0, V_reads=0, target_reads=0)


def pack(primary, exact, redraw):
    return torch.stack((primary, redraw), dim=1).cpu(), exact.cpu()


class FrozenBlindPrior(nn.Module):
    def __init__(self, parent, head):
        super().__init__()
        self.parent, self.head = parent, head

    def forward(self, *terms):
        observed, _, anchor, removed, active = terms
        controls = self.parent.parent(*terms)
        base = controls[-2]
        old, radius = native_budget(base, anchor, removed)
        inputs = observed, anchor, base, old, radius, active
        nominal = self.parent.head.details(*inputs)
        outputs, *_ = self.head(inputs, nominal.edit, nominal.origin)
        return (*controls, *(base + edit for edit in outputs))


def verify_blind(prior, observed):
    """Perturb the complete withheld set and check both its mean and covariance."""
    fold = 0
    grid = observed.unflatten(-1, (CHIRPS, CHIRP_POINTS))
    hidden = prior.phases == fold
    change = (0.3 + 0.2j) * grid.abs().mean(-1, keepdim=True)
    changed = torch.where(hidden, grid + change, grid)
    original = prior.fold_prior(grid, fold)
    altered = prior.fold_prior(changed, fold)
    for one, two in zip(original, altered, strict=True):
        torch.testing.assert_close(one, two, atol=0., rtol=0.)


def waveform_risk(model, observed, reference, fold):
    observed = observed.unflatten(-1, (CHIRPS, CHIRP_POINTS))
    reference = reference.unflatten(-1, (CHIRPS, CHIRP_POINTS))
    return prior_objective(model.fold_prior(observed, fold), reference, model.phases == fold)


def verify_readouts(inputs, nominal, origin, outputs):
    _, _, _, old, radius, active = inputs
    torch.testing.assert_close(outputs[0], nominal, atol=0., rtol=0.)
    torch.testing.assert_close((outputs[1] - origin).norm(dim=-1), (nominal - origin).norm(dim=-1),
                               rtol=5e-4, atol=2e-5)
    for edit in outputs:
        if not torch.isfinite(edit).all() or torch.count_nonzero(edit[~active]):
            raise ValueError('Blind prior violates the low-noise bypass or returned nonfinite IQ')
        if torch.any((old + edit).norm(dim=-1)[active] > radius[active] + 2e-5):
            raise ValueError('Blind prior exceeds the existing native correction budget')


def measure(aperture, inputs, exact, outputs, prior, posterior):
    errors = tuple(packet_mse(aperture(edit - exact)) for edit in outputs)
    reference = inputs[2] + exact
    power = packet_mse(reference).clamp_min(1e-8)
    blind_error = prior.mean.flatten(-2) - reference
    prior_error = packet_mse(blind_error) / power
    fused_error = packet_mse(posterior - reference) / power
    uncertainty = (prior.diagonal_i + prior.diagonal_q).flatten(1)
    calibration = (blind_error.abs().square() / uncertainty.clamp_min(1e-8)).mean(-1)
    return torch.stack((*errors, prior_error, fused_error, calibration), dim=-1)


def fit(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    contract = source_contract(source)
    data, receivers, ids, _ = source_role(source, contract, 'U_s')
    parent = load_nominal(rt, contract)
    observer, threshold = exact_shape_parent(rt, contract)
    observer.eval().requires_grad_(False)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    example_fn = partial(example, observer, dura, threshold, parent.parent)
    batches = partial(pair_batches, pack, data, ids, receivers)
    panels, heldout, _ = exact_panels(receivers, private=True)
    bind_redraw_simulator(rt['release_root'])
    stamp = stamp_for(rt, contract)

    torch.manual_seed(SEED)
    head = MaskedPacketPrior(cross_chirp=use_cross_chirp(rt)).to(DEVICE)
    with ThreadPoolExecutor(max_workers=6) as pool:
        pairs, references = next(batches(VIEWS[-1], panels[-1, :2], pool))
        raw, reference = pairs[:, 0].to(DEVICE).contiguous(), references.to(DEVICE)
        if torch.equal(pairs[:, 0], pairs[:, 1]):
            raise ValueError('The two source-U simulator observations must have distinct noise')
        inputs, exact, *_ = example_fn(raw, reference)
        with torch.no_grad():
            if not inputs[-1].any():
                raise ValueError('Real source-U smoke needs an active correction')
            nominal = parent.head.details(*inputs)
            torch.testing.assert_close(parent.head(*inputs), nominal.edit, atol=0., rtol=0.)
            outputs, *_ = head(inputs, nominal.edit, nominal.origin)
            verify_readouts(inputs, nominal.edit, nominal.origin, outputs)
            verify_blind(head, raw)
        risk = waveform_risk(head, raw, reference, 0)
        output_grad, = torch.autograd.grad(risk, head.readout.weight)
        if not torch.isfinite(output_grad).all() or not torch.count_nonzero(output_grad):
            raise ValueError('The exact source-U likelihood does not train the blind head')
        write(root / 'smoke.json', dict(stamp, status='PASS', observations=len(raw)))
        print('R31_BLIND_PRIOR_REAL_SOURCE_SMOKE PASS', flush=True)

        cache = []
        for scene, rows in zip(VIEWS, panels, strict=True):
            cache.append(tuple(torch.cat(items) for items in zip(*batches(scene, rows, pool), strict=True)))
            print('R31_BLIND_PRIOR_CACHE', scene, len(rows), flush=True)

    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-4)
    rng = np.random.default_rng(SEED + 182)
    for step in range(1, STEPS + 1):
        pairs, references = cache[(step - 1) % len(cache)]
        rows = torch.tensor(rng.choice(len(pairs), FIT_BATCH, replace=False).tolist(), dtype=torch.long)
        observed = pairs[rows].flatten(0, 1).to(DEVICE)
        wanted = references[rows].repeat_interleave(2, dim=0).to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        risk = waveform_risk(head, observed, wanted, (step - 1) % FOLDS)
        risk.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step <= 2 or step % 256 == 0:
            print('R31_BLIND_PRIOR_UPDATE', step, float(risk.detach()), flush=True)
    del cache
    with (root / FIT_FILE).open('xb') as stream:
        torch.save(head.state_dict(), stream)

    head.eval().requires_grad_(False)
    aperture = parent.parent.aperture.aperture
    evidence = {}
    with torch.no_grad(), ThreadPoolExecutor(max_workers=6) as pool:
        for scene in VIEWS:
            values = []
            for pairs, references in batches(scene, heldout, pool):
                inputs, exact, *_ = example_fn(pairs[:, 0].to(DEVICE).contiguous(), references.to(DEVICE))
                nominal = parent.head.details(*inputs)
                outputs, prior, posterior = head(inputs, nominal.edit, nominal.origin)
                values.append(measure(aperture, inputs, exact, outputs, prior, posterior))
            combined = torch.cat(values)
            if not combined.isfinite().all():
                raise ValueError('Nonfinite source holdout blind-prior diagnostics')
            evidence[scene] = dict(n=len(combined), mean=combined.mean(0).tolist())
    write(root / 'source-u-holdout.json', dict(metrics=HOLDOUT_METRICS, by_scene=evidence, target_reads=0))
    write(root / 'fit.json', dict(stamp, status='SOURCE_FROZEN', steps=STEPS,
                                physical_packets=panels.size, heldout_packets=len(heldout),
                                parameters=sum(p.numel() for p in head.parameters())))


def frozen_blind_prior(rt, contract):
    root = Path(rt['run_root'])
    stamp = stamp_for(rt, contract)
    for name, expected in (('smoke.json', dict(stamp, status='PASS')),
                           ('fit.json', dict(stamp, status='SOURCE_FROZEN', steps=STEPS))):
        evidence = read(root / name)
        if any(evidence.get(key) != value for key, value in expected.items()):
            raise ValueError('Incomplete or incompatible blind prior source fit')
    parent = load_nominal(rt, contract)
    model = MaskedPacketPrior(cross_chirp=use_cross_chirp(rt)).to(DEVICE)
    model.load_state_dict(torch.load(root / FIT_FILE, map_location=DEVICE, weights_only=True))
    return FrozenBlindPrior(parent, model).eval().requires_grad_(False)
