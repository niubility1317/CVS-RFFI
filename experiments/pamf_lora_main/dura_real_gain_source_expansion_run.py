"""Refit the strongest shared relative MAP recipe with twice the legal source U coverage."""

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_directional_likelihood_run as directional
from experiments.pamf_lora_main import dura_real_gain_relative_map_run as relative
from experiments.pamf_lora_main.dura_real_gain_guarded_observation import (
    BLIND_FIT,
    BLIND_RELEASE,
    bind_clean_readout,
)
from experiments.pamf_lora_main.dura_real_gain_relative_map import PROFILE_FIELDS, RelativeMapRecovery
from experiments.pamf_lora_main.dura_real_gain_source_expansion import expanded_source_pairs


RUN = '20261203-phase1-unified-r17-expanded-source-s2026123071-r01'
MODULE = 'experiments.pamf_lora_main.dura_real_gain_source_expansion_run'
SEEDS = dict(lora=2026123071, wisig=2026123079)
STEPS = 4800
HISTORY = (*directional.HISTORY, directional)
EXCLUSIONS = dict(lora=[], wisig=[run.RUN for run in HISTORY])
ARMS = ('first', 'candidate', 'strong_anchor', 'gain_disabled', 'clean_readout_disabled')


def panel(rt, dataset):
    return relative.select_panel(rt, dataset, run_id=RUN, seed=SEEDS[dataset],
                                 history=HISTORY, exclusions=EXCLUSIONS)


def fit_identity(dataset):
    return dict(relative.fit_identity(dataset), run_id=RUN, steps=STEPS, evaluation_seed=SEEDS[dataset],
                source_cache_multiplier=2, retained_source_holdout=True,
                clean_readout='native_real_gain' if dataset == 'lora' else BLIND_FIT)


def worker(rt, dataset, gpu):
    budget = relative.core.SourceBudget(relative.FIT_SEEDS[dataset], STEPS, relative.BATCH[dataset],
                                        2 * relative.coverage.PER_SESSION[dataset], relative.HOLDOUT, relative.LR)
    relative.run_candidate(rt, dataset, gpu, model_type=RelativeMapRecovery, budget=budget,
                           fit_contract=fit_identity, smoke_check=relative.source_smoke, arm_names=ARMS,
                           build_panel=panel, profile_fields=PROFILE_FIELDS,
                           ablations=({'real_gain': False},), bind_readout=bind_clean_readout,
                           source_pair_loader=expanded_source_pairs)


def frozen(root, dataset):
    fixed, predictions = relative.frozen_profile(root, dataset, run_id=RUN, arms=ARMS, seeds=SEEDS,
        fit_contract=fit_identity, exclusions=EXCLUSIONS, profile_fields=PROFILE_FIELDS)
    plan = read(root/'source-pair-plan.json')
    prior = relative.coverage.PER_SESSION[dataset] * relative.coverage.SESSION_COUNTS[dataset]
    if (plan['status'], plan['dataset'], plan['prior_count'], plan['added'], plan['target_access']) != (
            'SOURCE_EXPANSION_READY', dataset, prior, prior, False):
        raise ValueError('The expanded source fit must use the registered additional source U rows')
    return fixed, predictions


def score(args):
    relative.score_profile(args, validate=frozen, run_id=RUN)


def publish(args):
    parent = relative.coverage.RUNS['lora']
    relative.publish_profile(args, run_id=RUN, runner=MODULE, history=HISTORY,
                             extra_dependencies=(f'releases/{BLIND_RELEASE}', f'runs/{BLIND_FIT}',
                                                 f'releases/{parent}-release/code'))


if __name__ == '__main__':
    relative.native_main(__doc__, run_id=RUN, runner=MODULE, validate=frozen, predict=worker,
                         publish=publish, score=score)
