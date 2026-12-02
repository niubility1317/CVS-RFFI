"""Fit the positive observation-residual DURA on legal native source pairs."""

import torch

from experiments.pamf_lora_main import dura_real_gain_relative_map_run as previous
from experiments.pamf_lora_main.dura_real_gain_observed_residual import PROFILE_FIELDS, ObservedResidualRecovery


RUN = '20261202-phase1-unified-r17-observed-residual-s2026122901-r02'
MODULE = 'experiments.pamf_lora_main.dura_real_gain_observed_residual_run'
core = previous.core
SEEDS = dict(lora=2026122901, wisig=2026122909)
HISTORY = (*previous.HISTORY, previous)
EXCLUSIONS = dict(lora=[], wisig=[item.RUN for item in HISTORY])
ARMS = ('first', 'candidate', 'strong_anchor', 'observation_term_disabled', 'prior_gain_disabled')


def panel(rt, dataset):
    return previous.select_panel(rt, dataset, run_id=RUN, seed=SEEDS[dataset],
                                 history=HISTORY, exclusions=EXCLUSIONS)


def fit_identity(dataset):
    return dict(previous.fit_identity(dataset), run_id=RUN, evaluation_seed=SEEDS[dataset],
                positive_observed_residual_gain=True, direct_observation_rhs=True, new_measurement_heads=2)


def source_smoke(model, source, sample, reference, teacher, dataset, *, atol):
    context, action = model.observe(sample)
    with torch.no_grad():
        expected = (source.original.packet(sample)[0] if dataset == 'lora'
                    else source.original.physical(sample)[0])
        for value in core.restore(model, sample, dataset, readout=True):
            torch.testing.assert_close(value, expected, rtol=0., atol=atol)
        opened = context._replace(strength=torch.ones_like(context.strength))
    first, final, _ = model.refine(opened, action)
    scores = teacher(torch.cat((first, final))).unflatten(0, (2, len(sample)))
    loss = -(reference.softmax(-1) * scores.log_softmax(-1)).sum(-1).mean()
    probes = [(f'temporal stage {i}', p.temporal.out.weight) for i, p in enumerate(model.priors, 1)]
    # A uniform gain bias can cancel under frozen recognizer normalization.
    # Weights on varying spectral features test the route used by the optimizer.
    probes.extend((f'spectral prior stage {i}', p.spectral.gain[-1].weight)
                  for i, p in enumerate(model.priors, 1))
    probes.extend((f'measurement stage {i}', gain.gain[-1].weight)
                  for i, gain in enumerate(model.measurement_gain, 1))
    gradients = torch.autograd.grad(loss, [parameter for _, parameter in probes])
    for (name, _), gradient in zip(probes, gradients, strict=True):
        if not bool(gradient.isfinite().all() & (gradient.abs().sum() > 0.)):
            raise ValueError(f'{name} needs a finite nonzero real-source output-weight gradient')
    print('OBSERVED_RESIDUAL_REAL_SOURCE_SMOKE_PASS', dataset, flush=True)


def worker(rt, dataset, gpu):
    budget = core.SourceBudget(previous.FIT_SEEDS[dataset], previous.STEPS, previous.BATCH[dataset],
                               previous.coverage.PER_SESSION[dataset], previous.HOLDOUT, previous.LR)
    previous.run_candidate(rt, dataset, gpu, model_type=ObservedResidualRecovery, budget=budget,
                           fit_contract=fit_identity, smoke_check=source_smoke, arm_names=ARMS,
                           build_panel=panel, profile_fields=PROFILE_FIELDS,
                           ablations=({'observation_term': False}, {'real_gain': False}),
                           additional_state='measurement_gain')


def frozen(root, dataset):
    fixed, predictions = previous.frozen_profile(root, dataset, run_id=RUN, arms=ARMS, seeds=SEEDS,
        fit_contract=fit_identity, exclusions=EXCLUSIONS, profile_fields=PROFILE_FIELDS)
    if not (root/'measurement_gain.pt').is_file():
        raise FileNotFoundError('Expected the final source-witnessed observation gain state')
    return fixed, predictions


def score(args):
    previous.score_profile(args, validate=frozen, run_id=RUN)


def publish(args):
    previous.publish_profile(args, run_id=RUN, runner=MODULE, history=HISTORY)


if __name__ == '__main__':
    previous.native_main(__doc__, run_id=RUN, runner=MODULE, validate=frozen, predict=worker,
                         publish=publish, score=score)
