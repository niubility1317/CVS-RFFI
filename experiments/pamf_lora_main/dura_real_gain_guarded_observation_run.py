"""Screen paired source margins and exact native protection on both datasets."""

from experiments.pamf_lora_main import dura_real_gain_observed_residual_run as observed
from experiments.pamf_lora_main import dura_real_gain_relative_map_run as relative
from experiments.pamf_lora_main.dura_real_gain_guarded_observation import (
    BLIND_FIT, BLIND_RELEASE, bind_clean_readout, pair_margin_loss,
)
from experiments.pamf_lora_main.dura_real_gain_observed_residual import PROFILE_FIELDS, ObservedResidualRecovery
from experiments.pamf_lora_main.dura_real_gain_source_dual_stage import difficult_pair_loss


RUN = '20261203-phase1-unified-r17-guarded-observation-s2026123011-r01'
MODULE = 'experiments.pamf_lora_main.dura_real_gain_guarded_observation_run'
SEEDS = dict(lora=2026123011, wisig=2026123019)
HISTORY = (*observed.HISTORY, observed)
EXCLUSIONS = dict(lora=[], wisig=[run.RUN for run in HISTORY])
ARMS = (*observed.ARMS, 'clean_readout_disabled')


def panel(rt, dataset):
    return relative.select_panel(rt, dataset, run_id=RUN, seed=SEEDS[dataset],
                                 history=HISTORY, exclusions=EXCLUSIONS)


def fit_identity(dataset):
    return dict(observed.fit_identity(dataset), run_id=RUN, evaluation_seed=SEEDS[dataset],
                paired_source_margin=True,
                clean_readout='native_real_gain' if dataset == 'lora' else BLIND_FIT)


def paired_source_loss(logits, soft_clean, baseline):
    return difficult_pair_loss(logits, soft_clean, baseline) + pair_margin_loss(logits, soft_clean, baseline)


def worker(rt, dataset, gpu):
    budget = relative.core.SourceBudget(relative.FIT_SEEDS[dataset], relative.STEPS, relative.BATCH[dataset],
                                        relative.coverage.PER_SESSION[dataset], relative.HOLDOUT, relative.LR)
    relative.run_candidate(rt, dataset, gpu, model_type=ObservedResidualRecovery, budget=budget,
                           fit_contract=fit_identity, smoke_check=observed.source_smoke,
                           arm_names=ARMS, build_panel=panel, profile_fields=PROFILE_FIELDS,
                           ablations=({'observation_term': False}, {'real_gain': False}),
                           additional_state='measurement_gain', extra_loss=paired_source_loss,
                           bind_readout=bind_clean_readout)


def frozen(root, dataset):
    fixed, predictions = relative.frozen_profile(root, dataset, run_id=RUN, arms=ARMS, seeds=SEEDS,
        fit_contract=fit_identity, exclusions=EXCLUSIONS, profile_fields=PROFILE_FIELDS)
    if not (root/'measurement_gain.pt').is_file():
        raise FileNotFoundError('Expected both trained observation-residual gain heads')
    return fixed, predictions


def score(args):
    relative.score_profile(args, validate=frozen, run_id=RUN)


def publish(args):
    relative.publish_profile(args, run_id=RUN, runner=MODULE, history=HISTORY,
                             extra_dependencies=(f'releases/{BLIND_RELEASE}', f'runs/{BLIND_FIT}'))


if __name__ == '__main__':
    relative.native_main(__doc__, run_id=RUN, runner=MODULE, validate=frozen, predict=worker,
                         publish=publish, score=score)
