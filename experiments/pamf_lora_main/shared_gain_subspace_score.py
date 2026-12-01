"""Score the preregistered receivers after both blind prediction rows are fixed."""

import argparse
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_gain_subspace as prediction
from experiments.pamf_lora_main.shared_trajectory_pilot_score import paired


HALF_MARGIN = 3
CLEAN_ALLOWANCE = 3


def frozen_pair(root, panel=prediction.PANEL):
    state = read(root/'state.json')
    expected = dict(run_id=panel.run_id, status=prediction.COMPLETE, datasets=list(prediction.ROWS),
                    target_truth_read=False, views=list(prediction.VIEWS))
    if any(state.get(k) != v for k, v in expected.items()):
        raise ValueError('Both blind matrices must freeze before independent scoring')
    result = {}
    for dataset in prediction.ROWS:
        count, _, batch = prediction.row_shape(dataset, panel)
        folder = root/dataset
        mark = read(folder/'frozen.json')
        expected = dict(status='PREDICTIONS_FROZEN', dataset=dataset, count=count, batch=batch,
                        modes=list(prediction.modes(dataset, panel)), views=list(prediction.VIEWS),
                        controls_from=prediction.CONTROL, target_truth_read=False)
        if any(mark.get(k) != v for k, v in expected.items()):
            raise ValueError('Mismatched fixed prediction handles')
        if dataset=='wisig' and mark.get('wisig_split', 'cross_rx')!=panel.wisig_split:
            raise ValueError('Frozen WiSig predictions do not match the preregistered test split')
        with np.load(folder/'predictions.npz', allow_pickle=False) as archive:
            if set(archive.files) != {'ids', *prediction.VIEWS}:
                raise ValueError('Incomplete frozen views')
            ids, views = archive['ids'], {view: archive[view] for view in prediction.VIEWS}
        if ids.shape != (count,) or len(set(ids.tolist())) != count:
            raise ValueError('Incomplete or repeated physical IDs')
        if dataset == 'lora' and not np.array_equal(ids, np.arange(panel.lora_start, panel.lora_start+count)):
            raise ValueError('Unregistered LoRa physical positions')
        for values in views.values():
            prediction.validate_predictions(values, dataset, panel)
        result[dataset] = ids, views, mark
    return result


def summarize(dataset, receiver, matrices, label, day, panel=prediction.PANEL):
    count = prediction.COUNT
    if label.shape != (count,) or day.shape != label.shape:
        raise ValueError('Expected exactly one registered receiver and score count')
    rng = np.random.default_rng(panel.seed+1)
    halves = np.array_split(rng.permutation(count), 2)
    draws = rng.integers(0, count, (2000, count))
    modes = prediction.modes(dataset, panel)
    views = {}
    for view, pred in matrices.items():
        hits = dict(zip(modes, pred == label, strict=True))
        candidate = hits[modes[-1]]
        groups = {}
        for name, values in (('tx', label), ('day', day)):
            groups[name] = {}
            for group in np.unique(values):
                mask = values == group
                groups[name][str(group)] = dict(count=int(mask.sum()),
                    correct={model: int(hit[mask].sum()) for model, hit in hits.items()},
                    pair_nets={model: int(candidate[mask].sum()-hits[model][mask].sum()) for model in modes[:-1]})
        views[view] = dict(correct={key: int(accuracy.sum()) for key, accuracy in hits.items()}, groups=groups,
                           pairs={key: paired(candidate, hits[key], draws, halves) for key in modes[:-1]})
        if 'physical_subspace_proposal' in hits:
            original = hits['direct'] | hits['r17'] | hits['real_gain']
            proposal = hits['physical_subspace_proposal']
            anchor = hits['real_gain' if dataset=='lora' else 'r17']
            views[view]['lawful_proposal_coverage'] = dict(
                original_union=int(original.sum()), all_union=int((original|proposal).sum()),
                unique_fusion=int((proposal & ~original).sum()),
                recoverable_anchor_errors=int(((original|proposal) & ~anchor).sum()),
                realized_anchor_repairs=int((candidate & ~anchor).sum()))
    urban = views['practical_low_urban']['pairs']
    clean = views['clean']['pairs']
    gates = {model: min(urban[model]['half_nets']) >= HALF_MARGIN and clean[model]['net'] >= -CLEAN_ALLOWANCE
             for model in modes[:4]}
    return dict(status='ANALYZED', run_id=panel.run_id, truth_last=True, dataset=dataset, receiver=receiver,
                count=count, views=views, promotion=dict(controls=gates, passed=all(gates.values()),
                half_margin=HALF_MARGIN, clean_allowance=CLEAN_ALLOWANCE), bootstrap_draws=len(draws),
                bootstrap_seed=panel.seed+1, historical_formal_exposure=True)


def score_lora(ids, matrices, dataset_root, panel=prediction.PANEL):
    from experiments.pamf_lora_main.data import TARGET, label_ids, packet_indices, recording

    receiver = panel.lora_rx
    with tempfile.TemporaryDirectory(prefix='subspace_lora_truth_') as work:
        with zipfile.ZipFile(dataset_root/'multiple_receiver_test.zip') as archive:
            with recording(archive, f'{receiver}_test.h5', Path(work)) as capture:
                label = label_ids(capture, 2000)[packet_indices(2000, TARGET.index(receiver))][ids]
    return summarize('lora', receiver, matrices, label, np.full(len(ids), 'unavailable'), panel)


def score_wisig(ids, matrices, project, panel=prediction.PANEL):
    config = project/'runs'/prediction.WISIG_F/'configs'/f'score__{prediction.WISIG_ROW}.json'
    truth = read(Path(read(config)['tests'][panel.wisig_split]['truth']))
    receiver = panel.wisig_rx
    selected = [i for i, key in enumerate(ids) if str(truth[str(key)]['receiver']) == receiver]
    if len(selected) < prediction.COUNT:
        raise ValueError('Preregistered blind WiSig pool has insufficient receiver coverage')
    selected = np.asarray(selected[:prediction.COUNT], dtype=np.int64)
    rows = [truth[str(ids[index])] for index in selected]
    label = np.asarray([row['label'] for row in rows], dtype=np.int64)
    day = np.asarray([str(row['day']) for row in rows])
    result = summarize('wisig', receiver, {view: pred[:, selected] for view, pred in matrices.items()}, label, day, panel)
    result['wisig_split'] = panel.wisig_split
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=tuple(prediction.ROWS))
    candidates = parser.add_mutually_exclusive_group()
    candidates.add_argument('--learned', action='store_true')
    candidates.add_argument('--phase-preserving', action='store_true')
    candidates.add_argument('--action-gain', action='store_true')
    candidates.add_argument('--two-stage-prior', action='store_true')
    candidates.add_argument('--warm-prior-gain', action='store_true')
    candidates.add_argument('--warm-prior-gain-retry', action='store_true')
    candidates.add_argument('--posterior-risk', action='store_true')
    candidates.add_argument('--paired-regret', action='store_true')
    candidates.add_argument('--spectral-precision', action='store_true')
    candidates.add_argument('--crossfit-action', action='store_true')
    candidates.add_argument('--first-prior-realgain', action='store_true')
    candidates.add_argument('--inline-prior-gain', action='store_true')
    candidates.add_argument('--balanced-prior-gain', action='store_true')
    candidates.add_argument('--dualview-prior-gain', action='store_true')
    candidates.add_argument('--terminal-prior-gain', action='store_true')
    candidates.add_argument('--correctable-prior-gain', action='store_true')
    candidates.add_argument('--repair-margin-prior-gain', action='store_true')
    candidates.add_argument('--unified-corrective-map', action='store_true')
    candidates.add_argument('--unified-guarded-map', action='store_true')
    candidates.add_argument('--unified-observation-precision', action='store_true')
    candidates.add_argument('--unified-action-refinement', action='store_true')
    candidates.add_argument('--unified-compound-views', action='store_true')
    candidates.add_argument('--unified-classwise-distillation', action='store_true')
    candidates.add_argument('--unified-local-phase-map', action='store_true')
    for option in ('root', 'reference', 'output'):
        parser.add_argument('--'+option, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or os.environ.get('CUDA_VISIBLE_DEVICES') not in ('', '-1'):
        parser.error('Expected independent CPU scoring and an unused output root')
    panel = prediction.PANEL
    if args.learned or args.phase_preserving:
        from experiments.pamf_lora_main import shared_learned_physical_gain as learned
        panel = learned.PHASE_PANEL if args.phase_preserving else learned.PANEL
    if args.action_gain:
        from experiments.pamf_lora_main.shared_observation_action_gain import PANEL
        panel = PANEL
    if args.two_stage_prior:
        from experiments.pamf_lora_main.shared_two_stage_gain_prior import PANEL
        panel = PANEL
    if args.warm_prior_gain or args.warm_prior_gain_retry:
        from experiments.pamf_lora_main.shared_warm_prior_gain import PANEL, RETRY_PANEL
        panel = RETRY_PANEL if args.warm_prior_gain_retry else PANEL
    if args.posterior_risk:
        from experiments.pamf_lora_main.shared_posterior_risk import PANEL
        panel = PANEL
    if args.paired_regret:
        from experiments.pamf_lora_main.shared_paired_regret import PANEL
        panel = PANEL
    if args.spectral_precision:
        from experiments.pamf_lora_main.shared_spectral_precision import PANEL
        panel = PANEL
    if args.crossfit_action:
        from experiments.pamf_lora_main.shared_crossfit_action import PANEL
        panel = PANEL
    if args.first_prior_realgain:
        from experiments.pamf_lora_main.shared_first_prior_realgain import PANEL
        panel = PANEL
    if args.inline_prior_gain:
        from experiments.pamf_lora_main.shared_inline_prior_gain import PANEL
        panel = PANEL
    if args.balanced_prior_gain:
        from experiments.pamf_lora_main.shared_balanced_prior_gain import PANEL
        panel = PANEL
    if args.dualview_prior_gain:
        from experiments.pamf_lora_main.shared_dualview_prior_gain import PANEL
        panel = PANEL
    if args.terminal_prior_gain:
        from experiments.pamf_lora_main.shared_terminal_prior_gain import PANEL
        panel = PANEL
    if args.correctable_prior_gain:
        from experiments.pamf_lora_main.shared_correctable_prior_gain import PANEL
        panel = PANEL
    if args.repair_margin_prior_gain:
        from experiments.pamf_lora_main.shared_repair_margin_prior_gain import PANEL
        panel = PANEL
    if args.unified_corrective_map:
        from experiments.pamf_lora_main.unified_corrective_map import PANEL
        panel = PANEL
    if args.unified_guarded_map:
        from experiments.pamf_lora_main.unified_guarded_map import PANEL
        panel = PANEL
    if args.unified_observation_precision:
        from experiments.pamf_lora_main.unified_observation_precision import PANEL
        panel = PANEL
    if args.unified_action_refinement:
        from experiments.pamf_lora_main.unified_action_refinement import PANEL
        panel = PANEL
    if args.unified_compound_views:
        from experiments.pamf_lora_main.unified_compound_views import PANEL
        panel = PANEL
    if args.unified_classwise_distillation:
        from experiments.pamf_lora_main.unified_classwise_distillation import PANEL
        panel = PANEL
    if args.unified_local_phase_map:
        from experiments.pamf_lora_main.unified_local_phase_map import PANEL
        panel = PANEL
    ids, matrices, mark = frozen_pair(args.root, panel)[args.dataset]
    score = score_lora if args.dataset == 'lora' else score_wisig
    result = score(ids, matrices, args.reference, panel)
    result.update(prediction_cost=mark, data_scope='one registered receiver, never used for model fitting')
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output/'scores.json', result)
    print('SUBSPACE_INDEPENDENT_SCORE_COMPLETE', args.dataset, flush=True)


if __name__ == '__main__':
    main()
