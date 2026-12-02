"""Train a WiSig-specific readout of the existing two-sided echo recovery core."""

import argparse
from copy import deepcopy
from pathlib import Path
import os

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_recent_formal import RUNS as FORMAL_RUNS
from experiments.pamf_lora_main import dura_real_gain_soft_identity_risk_run as source
from experiments.pamf_lora_main import dura_real_gain_source_stable_metric_run as panels
from experiments.pamf_lora_main import dura_real_gain_stage_echo_run as echo
from experiments.pamf_lora_main.dura_real_gain_echo_identity import (
    CLEAN_TRUST_LIMIT, ECHO_INITIAL_DOSE, ECHO_LR, FULL_TRUST, EchoIdentityRecovery,
)


DATASET = 'wisig'
RUNS = {DATASET: '20261202-phase1-wisig-echo-identity-s2026121429-r01'}
GPU = 7
MINIMUM_FREE_MIB = 8192
PRIOR_FORMAL = FORMAL_RUNS[DATASET]
VIEWS = panels.VIEWS[DATASET]
ABLATIONS = {'without_echo': 'no_echo_', 'without_clean_guard': 'no_raw_keep_'}
base = echo.base


def expected(dataset):
    return dict(source.expected(dataset), method='r07_echo_joint_soft_identity_risk', echo_lags=list(echo.LAGS),
                echo_l1_limit=echo.ECHO_LIMIT, echo_initial_dose=ECHO_INITIAL_DOSE, echo_dose_lr=ECHO_LR,
                trainable_echo_dose=True, R07_R02_frozen=True, initial_echo_transfer='source_forward_regression',
                trainable=['shared_stage_real_gain_conditioner', 'R17_all_priors', 'four_real_echo_attenuations'],
                preserve_received_below_trust=CLEAN_TRUST_LIMIT, use_full_posterior_above_trust=FULL_TRUST)


@torch.no_grad()
def check_initial(model, raw, *, dataset):
    _, _, anchor, _ = base.native_parts(model.original, raw, dataset)
    recover = model.recover(raw, enable_observation_action=False, enable_output_refinement=False)
    torch.testing.assert_close(recover[0], anchor, rtol=0, atol=0)
    guarded, _, _, _ = base.native_parts(model, raw, dataset, routing=echo.stage.ROUTING)
    if guarded.shape != raw.shape or guarded.dtype != raw.dtype or not bool(guarded.isfinite().all()):
        raise ValueError('The trained branch must preserve native WiSig IQ')


def fit(rt, *, smoke):
    echo.previous.fit(rt, smoke=smoke, anchor=expected(DATASET)['source_anchor'],
                      architecture=EchoIdentityRecovery, fit_contract=expected, smoke_check=check_initial,
                      prior_learning_rate=source.base_run.PRIOR_LR, training_endpoints=source.base_run.training_endpoints,
                      training_readout=source.objective.training_readout,
                      extra_groups=lambda model: ((model.echo_dose, ECHO_LR),),
                      batch_sizes=None if smoke else source.BATCH)


@torch.no_grad()
def predict(rt, *, architecture=EchoIdentityRecovery, fit_contract=expected, front_control_factory=None,
            extra_controls=()):
    numerical_policy()
    root = Path(rt['run_root'])
    archive, source_iq, ids, original, reader = base.bind_source(rt)
    from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
    from experiments.pamf_lora_main.dura_real_gain_spectral_prior_run import latency

    proof = read(root / 'fit.json')
    checkpoint = torch.load(root / 'model.pt', map_location=base.DEVICE, weights_only=True)
    if checkpoint['proof'] != proof or any(proof.get(k) != v for k, v in fit_contract(DATASET).items()):
        raise ValueError('Expected the newly fixed legal source checkpoint')
    model = architecture(deepcopy(original), proof['source_anchor']).to(base.DEVICE).eval().requires_grad_(False)
    model.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    control = None if front_control_factory is None else front_control_factory(model)
    prefixes = tuple(ABLATIONS.values()) + (() if control is None else ('original_front_',))
    extra_models = tuple(factory(model) for _, factory in extra_controls)

    def decisions(waves):
        waveform = torch.cat(waves)
        if not bool(waveform.isfinite().all()):
            raise FloatingPointError('Nonfinite native IQ in a fixed prediction arm')
        logits = reader(waveform)
        if logits.shape != (len(waveform), 6) or not bool(logits.isfinite().all()):
            raise ValueError('Expected the original six-class WiSig default head')
        return np.from_dlpack(logits.argmax(1).to(torch.int16).cpu()).reshape(len(waves), -1)

    def classify(observations):
        raw = archive.joint.as_complex(observations)
        recovered, details = model.recover(raw, trace=True)
        result, without_guard = recovered[0], details[-1]
        without_echo = model.recover(raw, enable_observation_action=False)[0]
        anchor = original.physical(raw)[0]
        waves = (result, anchor, without_echo, without_guard)
        if control is not None:
            waves = (*waves, control.recover(raw)[0])
        current = decisions(waves)
        extra = decisions(tuple(variant.recover(raw)[0] for variant in extra_models)) if extra_models else ()
        dose = ((result - anchor).norm(dim=-1) / anchor.norm(dim=-1).clamp_min(1e-8)).tanh()
        return current[0], current[1], np.from_dlpack(dose.cpu()), *current[2:], *extra

    sample = archive.joint.source_io.packet_arrays(source_iq, ids[:2], DATASET)
    if classify(sample)[0].shape != (2,):
        raise ValueError('Expected real source no-query decoder and all diagnostics')
    latency(root, DATASET, sample[:1], lambda raw: (None, model.recover(raw)[0]), reader)
    write(root / 'source-echo-doses.json', dict(initial=ECHO_INITIAL_DOSE,
          fitted=model.echo_dose[0].sigmoid().tolist(), lags=list(echo.LAGS)))
    print('SOURCE_NO_QUERY_SMOKE_PASS', DATASET, flush=True)
    panel = read(root / 'panel.json')
    output = {}
    auxiliary = (*prefixes, *(prefix for prefix, _ in extra_controls))
    for view, observations in screen.wisig_observations(rt, panel, views=VIEWS):
        screen.store_view(output, view, (observations[i:i+128] for i in range(0, len(observations), 128)),
                          classify, auxiliary=auxiliary)
    screen.write_predictions(root, DATASET, panel['receiver'], panel['count'], output, views=VIEWS)


def score(args, *, policy=panels.POLICY, ablations=ABLATIONS, analyze=None):
    from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as scoring
    from experiments.pamf_lora_main.dura_real_gain_formal_score import load_vector, validate_frozen
    from experiments.pamf_lora_main.dura_real_gain_stationary_prior_formal import WISIG_COUNT
    from experiments.pamf_lora_main.dura_real_gain_windowed_prior_run import group_scores

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('Independent CPU scorer and an unused output required')
    if read(args.screen / 'state.json')['status'] != 'PREDICTIONS_FROZEN':
        raise ValueError('The complete declared WiSig screen must be frozen before scoring')
    panel, arrays = screen.frozen(args.screen, DATASET, **policy, views=VIEWS)
    extras = {k: {view: arrays[prefix + view] for view in VIEWS}
              for k, prefix in {'original_r17': 'anchor_', **ablations}.items()}
    count = panel['count']
    if any(x.dtype != np.int16 or x.shape != (count,) or ((x < 0) | (x >= 6)).any()
           for arm in extras.values() for x in arm.values()):
        raise ValueError('Expected all fixed mechanism predictions')
    previous = args.project / 'runs' / PRIOR_FORMAL / 'soft_identity'
    validate_frozen(previous, WISIG_COUNT, 'fusion')
    indices = np.asarray(panel['reference_indices'], dtype=np.int64)
    ids = np.load(previous / 'physical_ids.npy', allow_pickle=False)
    if ids[indices].tolist() != panel['physical_ids']:
        raise ValueError('The previous formal score must use the identical registered order')
    extras['previous_soft_identity'] = {
        view: load_vector(previous / f'{view}.prediction.npy', len(ids), 6)[indices] for view in VIEWS}

    def summarize(kind, predictions, labels, *, receiver, seed):
        result = scoring.finish(kind, predictions, labels, receiver=receiver, seed=seed, views=VIEWS)
        result['clean_pairs'] = {name: scoring.paired(predictions['candidate']['clean'], val['clean'], labels, seed)
                                 for name, val in predictions.items() if name != 'candidate'}
        result['by_tx'] = group_scores(predictions, labels, labels, VIEWS)
        truth = read(args.project/'runs'/'20260927-phase1-baselines-final-clean-satellite-m5-r01/data/truth.json')
        records = [truth[row] for row in panel['physical_ids']]
        if {str(row['receiver']) for row in records} != {'14-7'}:
            raise ValueError('Expected the fixed WiSig 14-7 receiver')
        dates = np.asarray([str(row['day']) for row in records])
        result['by_day'] = group_scores(predictions, labels, dates, VIEWS)
        result['receiver_hardware'] = '14-7'
        result['median_relative_iq_edit'] = {v: float(np.arctanh(np.median(arrays['dose_' + v]))) for v in VIEWS}
        if analyze is not None:
            result['factorial'] = analyze(predictions, labels, seed)
        return result

    result = scoring.score_wisig(args, panel, {v: arrays[v] for v in VIEWS}, additional=extras,
                                 views=VIEWS, summarize=summarize)
    write(args.output, result)
    print('ECHO_IDENTITY_INDEPENDENT_SCORE', args.output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='state', required=True)
    for state in ('dispatch', 'smoke', 'fit', 'predict'):
        actions.add_parser(state).add_argument('runtime', type=Path)
    publish = actions.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        publish.add_argument('--' + name, required=True, type=Path)
    truth = actions.add_parser('score')
    for name in ('screen', 'output', 'project'):
        truth.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    if args.state == 'score':
        score(args)
        return
    if args.state == 'publish':
        cache = echo.stage.registered.coverage.RUNS[DATASET]
        base.publish(args.repo, args.output, args.context, args.ssh_config, DATASET, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=(panels.shared.prior.screens.RUNS[DATASET],),
                     additional_sources=(f'{cache}/fit.json', f'{cache}/legal-source-pairs.pt'))
        return
    rt = read(args.runtime)
    if rt['dataset'] != DATASET or rt['run_id'] != RUNS[DATASET]:
        raise ValueError('Unexpected registered WiSig echo-identity experiment')
    if args.state == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, panels.panel, gpu_index=GPU, minimum_free_mib=MINIMUM_FREE_MIB)
    elif args.state == 'predict':
        predict(rt)
    else:
        fit(rt, smoke=args.state == 'smoke')


if __name__ == '__main__':
    main()
