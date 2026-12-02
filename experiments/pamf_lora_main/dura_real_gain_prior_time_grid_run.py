"""Compare two prior grid origins with the same frozen Practical restoration."""

import argparse
from copy import deepcopy
from functools import partial
import os
from pathlib import Path

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_echo_identity_run as echo_identity
from experiments.pamf_lora_main import dura_real_gain_late_shared_prior_run as panels
from experiments.pamf_lora_main import dura_real_gain_recent_formal as recent
from experiments.pamf_lora_main import dura_real_gain_rival_margin_run as rival
from experiments.pamf_lora_main.dura_real_gain_prior_time_grid import EDGE_TAPER, SHIFT, TwoPriorGrids
from experiments.pamf_restoration.models import complex_iq, pair


RUNS = {'lora': '20261203-phase1-lora-prior-time-grid-s2026120311-r02',
        'wisig': '20261203-phase1-wisig-prior-time-grid-s2026120319-r01'}
LORA_RETRY_OF = '20261203-phase1-lora-prior-time-grid-s2026120311-r01'
RECEIVERS = {'lora': 'n210_3', 'wisig': 'index-2'}
COUNTS = {'lora': 600, 'wisig': 800}
SEEDS = {'lora': 2026120311, 'wisig': 2026120319}
VIEWS = {'lora': ('clean', 'practical_low_urban'),
         'wisig': ('clean', 'practical_low_suburban')}
GPUS = {'lora': 0, 'wisig': 5}
BATCH = {'lora': 16, 'wisig': 128}
POLICY = dict(receivers=RECEIVERS, counts=COUNTS, seeds=SEEDS)
PARENTS = {'lora': recent.RUNS['lora'] + '/r07_echo', 'wisig': echo_identity.RUNS['wisig']}
LORA_PANEL = '20261202-phase1-unified-r17-relative-map-s2026122861-r01/lora'
WISIG_PANELS = (*rival.EXCLUDED_PANELS, rival.RUNS['wisig'])
base = echo_identity.base


class LoRaPriorGrids(TwoPriorGrids, recent.echo.EchoRecalibratedRecovery):
    pass


class WiSigPriorGrids(TwoPriorGrids, echo_identity.EchoIdentityRecovery):
    pass


GRID_MODELS = {'lora': LoRaPriorGrids, 'wisig': WiSigPriorGrids}
GRID_DESIGN = dict(shift=SHIFT, taper=EDGE_TAPER, origin_weights=[.5, .5], modified_stages=[2, 3])


def panel(rt):
    dataset = rt['dataset']
    if dataset == 'wisig':
        return panels.panel(rt, excluded_panels=WISIG_PANELS, excluded_count=2800,
                            count=COUNTS[dataset], seed=SEEDS[dataset])
    previous = read(Path(rt['project']) / 'runs' / LORA_PANEL / 'panel.json')
    excluded = np.asarray(previous['blind_order_indices'], dtype=np.int64)
    if (previous['receiver'] != RECEIVERS[dataset] or previous['status'] != 'FIXED_BEFORE_PREDICTION'
            or excluded.shape != (800,) or len(np.unique(excluded)) != 800
            or ((excluded < 0) | (excluded >= 2000)).any()):
        raise ValueError('Expected the registered LoRa N210-3 panel')
    pool = np.setdiff1d(np.arange(2000), excluded)
    rows = np.random.default_rng(SEEDS[dataset]).choice(pool, COUNTS[dataset], replace=False)
    return dict(status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=RECEIVERS[dataset],
                count=COUNTS[dataset], seed=SEEDS[dataset], historic_exposure=True,
                blind_order_indices=rows.tolist(), excluded_panels=[LORA_PANEL])


def retry_lora_panel(rt):
    failed = Path(rt['project']) / 'runs' / LORA_RETRY_OF
    previous = read(failed / 'panel.json')
    if read(failed / 'state.json')['status'] != 'FAILED' or previous != panel(rt):
        raise ValueError('LoRa retry requires the exact fixed panel from the renderer failure')
    return previous


def load_frozen(rt, inherited, candidate_types=GRID_MODELS):
    dataset = rt['dataset']
    root = Path(rt['project']) / 'runs' / PARENTS[dataset]
    proof = read(root / 'fit.json')
    registration = recent.echo if dataset == 'lora' else echo_identity
    if any(proof.get(name) != value for name, value in registration.expected(dataset).items()):
        raise ValueError('Expected the exact registered source-only parent fit')
    checkpoint = torch.load(root / 'model.pt', map_location=base.DEVICE, weights_only=True)
    if checkpoint['proof'] != proof:
        raise ValueError('Parent weights and training provenance disagree')
    candidate_type = candidate_types[dataset]
    parent_type = recent.echo.EchoRecalibratedRecovery if dataset == 'lora' else echo_identity.EchoIdentityRecovery
    models = (candidate_type(deepcopy(inherited), proof['source_anchor']), parent_type(inherited, proof['source_anchor']))
    for model in models:
        model.to(base.DEVICE).eval().requires_grad_(False)
        model.load_state_dict(checkpoint['model'], strict=True)
    return models, proof


@torch.no_grad()
def predict(rt, *, candidate_types=GRID_MODELS, design=GRID_DESIGN, policy=POLICY, source_diagnostic=None):
    numerical_policy()
    dataset, root = rt['dataset'], Path(rt['run_root'])
    archive, source, ids, inherited, reader = base.bind_source(rt)
    models, source_fit = load_frozen(rt, inherited, candidate_types)

    from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
    from experiments.pamf_lora_main.dura_real_gain_spectral_prior_run import latency

    def recover(model, wave):
        native = pair(wave) if dataset == 'wisig' else wave
        output = model(native, routing=recent.echo.stage.ROUTING)
        if output.shape != native.shape or output.dtype != native.dtype or not bool(output.isfinite().all()):
            raise ValueError('Frozen restoration must return finite native IQ')
        return complex_iq(output) if dataset == 'wisig' else output

    def classify(values):
        observed = archive.joint.as_complex(np.array(values, copy=True))
        current, parent = (recover(model, observed) for model in models)
        classes = 10 if dataset == 'lora' else 6
        logits = torch.stack((reader(current), reader(parent)))
        if logits.shape != (2, len(observed), classes) or not bool(logits.isfinite().all()):
            raise ValueError('Expected both frozen default-head predictions')
        decisions = np.from_dlpack(logits.argmax(-1).to(torch.int16).cpu()).copy()
        edit = ((current - parent).norm(dim=-1) / parent.norm(dim=-1).clamp_min(1e-8)).tanh()
        return decisions[0], decisions[1], np.from_dlpack(edit.cpu()).copy()

    sample = archive.joint.source_io.packet_arrays(source, ids[:2], dataset)
    if classify(sample)[0].shape != (2,):
        raise ValueError('Real source check requires two native outputs')
    if source_diagnostic is not None:
        source_diagnostic(rt, ids, models[0])
    for name, model in zip(('candidate', 'parent'), models, strict=True):
        location = root / name
        location.mkdir()
        latency(location, dataset, sample[:1], lambda raw: (None, recover(model, raw)), reader)
    write(root / 'model-source.json', dict(weights=PARENTS[dataset], source_fit=source_fit, updates=0, **design))
    print('REAL_SOURCE_NO_QUERY_SMOKE_PASS', dataset, flush=True)
    selected = read(root / 'panel.json')
    output = {}
    if dataset == 'lora':
        from experiments.pamf_lora_main import w24_joint_pamf

        observations = screen.lora_observations(rt, selected, w24_joint_pamf,
                                                batch_size=BATCH[dataset], views=VIEWS[dataset])
    else:
        views = screen.wisig_observations(rt, selected, views=VIEWS[dataset])
        observations = ((name, (samples[i:i + BATCH[dataset]] for i in range(0, len(samples), BATCH[dataset])))
                        for name, samples in views)
    for view, batches in observations:
        screen.store_view(output, view, batches, classify)
    screen.write_predictions(root, dataset, policy['receivers'][dataset], policy['counts'][dataset],
                             output, views=VIEWS[dataset])


def score(args, *, policy=POLICY, parent_name='unshifted_parent'):
    from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as paired
    from experiments.pamf_lora_main.dura_real_gain_windowed_prior_run import group_scores

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('Expected independent CPU scoring with a new output')
    dataset = args.dataset
    other = 'wisig' if dataset == 'lora' else 'lora'
    selected, values = screen.frozen(args.screen, dataset, **policy, views=VIEWS[dataset])
    screen.frozen(args.other_screen, other, **policy, views=VIEWS[other])
    views = VIEWS[dataset]
    parent = {name: values['anchor_' + name] for name in views}

    def summarize(kind, predictions, labels, *, receiver, seed):
        report = paired.finish(kind, predictions, labels, receiver=receiver, seed=seed, views=views)
        report['clean_pairs'] = {name: paired.paired(predictions['candidate']['clean'], result['clean'], labels, seed)
                                 for name, result in predictions.items() if name != 'candidate'}
        report['by_tx'] = group_scores(predictions, labels, labels, views)
        if kind == 'wisig':
            truth = read(args.project / 'runs/20260927-phase1-baselines-final-clean-satellite-m5-r01/data/truth.json')
            rows = [truth[row] for row in selected['physical_ids']]
            if {row['receiver'] for row in rows} != {'14-7'}:
                raise ValueError('Expected the registered WiSig receiver 14-7')
            report['by_day'] = group_scores(predictions, labels, np.asarray([row['day'] for row in rows]), views)
        report['median_relative_iq_edit'] = {scene: float(np.arctanh(np.median(values['dose_' + scene]))) for scene in views}
        return report

    evaluator = paired.score_lora if dataset == 'lora' else paired.score_wisig
    result = evaluator(args, selected, {name: values[name] for name in views},
                       additional={parent_name: parent}, views=views, summarize=summarize)
    write(args.output, result)
    print('NATIVE_PAIRED_INDEPENDENT_SCORE', dataset, args.output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    for stage in ('dispatch', 'predict'):
        stages.add_parser(stage).add_argument('runtime', type=Path)
    publish = stages.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        publish.add_argument('--' + name, required=True, type=Path)
    truth = stages.add_parser('score')
    for name in ('screen', 'other-screen', 'output', 'project', 'control-root', 'historical-root', 'dataset-root'):
        truth.add_argument('--' + name, type=Path, required=name in ('screen', 'other-screen', 'output'))
    for sub in (publish, truth):
        sub.add_argument('--dataset', choices=tuple(RUNS), required=True)
    args = parser.parse_args()
    if args.stage == 'score':
        score(args)
        return
    if args.stage == 'publish':
        dataset = args.dataset
        history = (LORA_PANEL, LORA_RETRY_OF) if dataset == 'lora' else WISIG_PANELS
        parent = PARENTS[dataset]
        base.publish(args.repo, args.output, args.context, args.ssh_config, dataset, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=history, additional_sources=(f'{parent}/fit.json', f'{parent}/model.pt'))
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected registered Practical prior grid run')
    if args.stage == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        select = retry_lora_panel if dataset == 'lora' else panel
        run_stages(args.runtime, rt, __spec__.name, select, gpu_index=GPUS[dataset], stages=('predict',))
    else:
        predict(rt)


if __name__ == '__main__':
    main()
