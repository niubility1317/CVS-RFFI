"""Train and screen direction-specific likelihood in the shared native DURA fusion."""

import torch

from experiments.pamf_lora_main import dura_real_gain_guarded_observation_run as guarded
from experiments.pamf_lora_main import dura_real_gain_observed_residual_run as observed
from experiments.pamf_lora_main import dura_real_gain_relative_map_run as relative
from experiments.pamf_lora_main import dura_real_gain_step_control_run as step
from experiments.pamf_lora_main.dura_real_gain_directional_likelihood import (
    PROFILE_FIELDS,
    DirectionalLikelihoodRecovery,
)
from experiments.pamf_lora_main.dura_real_gain_guarded_observation import (
    BLIND_FIT,
    BLIND_RELEASE,
    bind_clean_readout,
)


RUN = '20261203-phase1-unified-r17-directional-likelihood-s2026123061-r01'
MODULE = 'experiments.pamf_lora_main.dura_real_gain_directional_likelihood_run'
SEEDS = dict(lora=2026123061, wisig=2026123069)
HISTORY = (*step.HISTORY, step)
EXCLUSIONS = dict(lora=[], wisig=[run.RUN for run in HISTORY])
ARMS = ('first', 'candidate', 'strong_anchor', 'directional_disabled', 'clean_readout_disabled')


def panel(rt, dataset):
    return relative.select_panel(rt, dataset, run_id=RUN, seed=SEEDS[dataset],
                                 history=HISTORY, exclusions=EXCLUSIONS)


def fit_identity(dataset):
    return dict(guarded.fit_identity(dataset), run_id=RUN, evaluation_seed=SEEDS[dataset],
                receive_space_directional_likelihood=True, factors=[.5, 1.5])


def source_smoke(model, source, sample, reference, teacher, dataset, *, atol):
    observed.source_smoke(model, source, sample, reference, teacher, dataset, atol=atol)
    with torch.no_grad():
        context, action = model.observe(sample)
        _, stats = model.refine(context, action, profile=True)
    coefficients = stats[..., -2:]
    torch.testing.assert_close(coefficients, torch.ones_like(coefficients), rtol=0., atol=0.)
    print('DIRECTIONAL_LIKELIHOOD_REAL_SOURCE_SMOKE_PASS', dataset, flush=True)


def worker(rt, dataset, gpu):
    budget = relative.core.SourceBudget(relative.FIT_SEEDS[dataset], relative.STEPS, relative.BATCH[dataset],
                                        relative.coverage.PER_SESSION[dataset], relative.HOLDOUT, relative.LR)
    relative.run_candidate(rt, dataset, gpu, model_type=DirectionalLikelihoodRecovery, budget=budget,
                           fit_contract=fit_identity, smoke_check=source_smoke, arm_names=ARMS,
                           build_panel=panel, profile_fields=PROFILE_FIELDS,
                           ablations=({'directional': False},), additional_state='measurement_gain',
                           extra_loss=guarded.paired_source_loss, bind_readout=bind_clean_readout)


def frozen(root, dataset):
    fixed, predictions = relative.frozen_profile(root, dataset, run_id=RUN, arms=ARMS, seeds=SEEDS,
        fit_contract=fit_identity, exclusions=EXCLUSIONS, profile_fields=PROFILE_FIELDS)
    if not (root/'measurement_gain.pt').is_file():
        raise FileNotFoundError('Expected both trained measurement heads')
    return fixed, predictions


def score(args):
    relative.score_profile(args, validate=frozen, run_id=RUN)


def publish(args):
    relative.publish_profile(args, run_id=RUN, runner=MODULE, history=HISTORY,
                             extra_dependencies=(f'releases/{BLIND_RELEASE}', f'runs/{BLIND_FIT}'))


if __name__ == '__main__':
    relative.native_main(__doc__, run_id=RUN, runner=MODULE, validate=frozen, predict=worker,
                         publish=publish, score=score)
