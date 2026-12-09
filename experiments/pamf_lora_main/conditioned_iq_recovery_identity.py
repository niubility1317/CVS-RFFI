"""Frozen-default-head source V verification of the conditioned recoverers."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from experiments.cric_dura_comparison.io import tensor

from . import adaptive_iq_frontend_study as observations
from . import conditioned_iq_recovery_study as study
from .dura_real_gain_fit import activate_wisig_archive
from .observation_gain_exact_source_v_probe import replay_inputs
from .shared_practical_urban_run import source_teacher
from .unified_inherited_v_truth import CLASSES_PER_SIDE, SOURCE, WISIG_RELEASE, load_array, lora_source, source_truth, wisig_config


PARENT = '20261206-phase1-shared-clean-teacher-lora-wisig-s2026120541-r98'
SEED = 2026121093
PER_RX = 60
FRESH_PER_RX = 120
WISIG_DELAY = 24


def panel(project, side, split='first'):
    folder = project / 'runs' / PARENT / side
    evidence = json.loads((folder / 'prediction.json').read_text(encoding='utf-8'))
    # The fixed historical producer does not put a source_role key into
    # its proof. replay_inputs independently checks the original V membership.
    if (evidence.get('status') != 'PREDICTIONS_FROZEN' or evidence.get('count') != 600
            or evidence.get('source_truth_reads') != 0 or evidence.get('target_reads') != 0):
        raise ValueError('Expected the registered source-V physical panel without truth')
    with np.load(folder / 'predictions.npz', allow_pickle=False) as data:
        ids, rx, day = (data[k] for k in ('ids', 'rx', 'day'))
    if split == 'fresh':
        return fresh_panel(project, side, ids)
    rng = np.random.default_rng(SEED)
    selected = np.sort(np.concatenate([rng.choice(np.flatnonzero(rx == r), PER_RX, replace=False)
                                       for r in np.unique(rx)]))
    if len(np.unique(ids)) != len(ids) or len(np.unique(rx)) != 5:
        raise ValueError('Source V receiver count or physical IDs differ from the registered panel')
    if split == 'second':
        selected = np.setdiff1d(np.arange(len(ids)), selected)
    return ids[selected], rx[selected], day[selected]


def fresh_panel(project, side, excluded):
    if side == 'wisig':
        _, root = wisig_config(project)
        role = load_array(root, 'roles')
        keep = role == 'V'
        ids, rx, day = (load_array(root, key)[keep] for key in ('physical_ids','rx','day'))
    else:
        with np.load(lora_source(project) / 'V_metadata.npz', allow_pickle=False) as meta:
            ids = meta['ids']
            rx = np.asarray(SOURCE)[meta['rx_i']]
        day = np.full(ids.shape, 'unavailable')
    rng = np.random.default_rng(SEED + 37)
    eligible = ~np.isin(ids, excluded)
    chosen = np.sort(np.concatenate([rng.choice(np.flatnonzero((rx==value)&eligible), FRESH_PER_RX, replace=False)
                                     for value in np.unique(rx)]))
    if len(chosen) != 5*FRESH_PER_RX or len(np.unique(ids[chosen])) != len(chosen):
        raise ValueError('Expected five receiver groups and unique fresh source-V packets')
    return ids[chosen], rx[chosen], day[chosen]


def aligned_receipt(waves, side, scene):
    if side != 'wisig' or scene == 'clean':
        return waves
    return np.pad(waves[:, WISIG_DELAY:], ((0, 0), (0, WISIG_DELAY)), mode='reflect')


def classifier_coordinates(recovered, archived, side, scene):
    if side != 'wisig' or scene == 'clean':
        return recovered
    return torch.cat((archived[:, :WISIG_DELAY], recovered[:, :-WISIG_DELAY]), dim=-1)


def complex_tensor(array, device):
    # Native torch 2.1 on N607 has no active NumPy 2 bridge.
    raw = np.ascontiguousarray(array, dtype=np.complex64)
    return torch.view_as_complex(tensor(raw.view(np.float32).reshape(*raw.shape, 2), device))


def prepare(project, side, root, frozen_front, split):
    ids, rx, day = panel(project, side, split)
    clean, replay = replay_inputs(project, side, ids, rx, day)
    front = joblib.load(frozen_front / 'fitted.joblib')
    policy = json.loads((frozen_front / 'policy.json').read_text(encoding='utf-8'))
    if front['side'] != side or policy['side'] != side:
        raise ValueError('Cannot construct features with the other dataset calibration')
    for scene in observations.SCENES:
        if scene == 'clean':
            archived = np.asarray(clean, dtype=np.complex64)
        else:
            archived = np.asarray([replay(i, scene)[0] for i in range(len(ids))], dtype=np.complex64)
        receive = aligned_receipt(archived, side, scene)
        cached = study.front_features(receive, side, front, policy)
        observations.save_npz(root / f'{scene}.npz', ids=ids, rx=rx, day=day, side=side, scene=scene,
                              archived=archived, **cached)
        print('SOURCE_V_RECEIVED_FROZEN', side, scene, len(ids), flush=True)


def reader(project, side):
    if side == 'wisig':
        activate_wisig_archive(project / 'releases' / WISIG_RELEASE)
    return source_teacher(dict(project=str(project)), side, differentiable=False)


@torch.no_grad()
def smoke(project, side, models_root, modes):
    device = 'cuda:0'
    recognize = reader(project, side)
    rng = np.random.default_rng(SEED)
    size = 256 if side == 'wisig' else 8192
    wave = complex_tensor(rng.normal(size=(1,size)) + 1j*rng.normal(size=(1,size)), device)
    taps = torch.zeros((1,9), dtype=wave.dtype, device=device)
    taps[:,4] = 1.
    state = torch.full((1,4), .01, device=device)
    evidence = torch.zeros((1,5,size), device=device)
    for mode in modes:
        model = study.restore_model(models_root / mode, side, device)
        result = model(wave, torch.zeros_like(wave), taps, state, evidence)
        logits = recognize(result)
        if logits.shape != (1, CLASSES_PER_SIDE[side]) or not bool(logits.isfinite().all()):
            raise ValueError('Real-checkpoint smoke could not produce original default-head logits')
    print('REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS', side, *modes, flush=True)


def method_modes(modes, doses, compare_aligned=False):
    nominal = (*study.CONTROL, *(m if amount == 1. else f'{m}_dose{amount:.2f}' for m in modes for amount in doses))
    return (*nominal, *(f'aligned_{mode}' for mode in nominal)) if compare_aligned else nominal


@torch.no_grad()
def predict(project, side, root, models_root, modes, batch, split, doses, compare_aligned):
    ids, rx, day = panel(project, side, split)
    device = 'cuda:0'
    recognize = reader(project, side)
    models = [study.restore_model(models_root / method, side, device) for method in modes]
    outputs = []
    for scene in observations.SCENES:
        data = observations.load_npz(root / f'{scene}.npz')
        if (str(data['side']) != side or str(data['scene']) != scene or not np.array_equal(data['ids'], ids)
                or not np.array_equal(data['rx'], rx) or not np.array_equal(data['day'], day)):
            raise ValueError('Source V frozen scene has an invalid contract')
        predictions, edits = [], []
        for a in range(0, len(ids), batch):
            sl = slice(a, a+batch)
            args = [complex_tensor(data[key][sl], device) if key in ('y', 'delta', 'taps')
                    else tensor(data[key][sl], device) for key in study.FIELDS]
            raw, y, delta, taps, state = complex_tensor(data['archived'][sl], device), *args[:4]
            readouts = [model(*args) for model in models]
            waves = (y + delta, study.linear_map(y, delta, taps, state),
                     *(candidate if amount == 1. else y + amount*(candidate-y)
                       for candidate in readouts for amount in doses))
            restored = (raw, *(classifier_coordinates(wave, raw, side, scene) for wave in waves))
            if compare_aligned:
                restored = (*restored, y, *waves)
            if not all(bool(wave.isfinite().all()) for wave in restored):
                raise FloatingPointError('Nonfinite source V recovery readout')
            logits = [recognize(wave) for wave in restored]
            if not all(score.shape == (len(raw), CLASSES_PER_SIDE[side]) and bool(score.isfinite().all())
                       for score in logits):
                raise ValueError('Frozen reader failed to produce its original class dimension')
            predictions.append(np.asarray([score.argmax(-1).tolist() for score in logits], dtype=np.int16))
            edits.append(np.asarray([(wave - raw).abs().square().mean(-1).sqrt().tolist() for wave in restored]))
        if scene == 'clean' and not np.all(np.concatenate(edits, axis=1) == 0.):
            print('SOURCE_V_CLEAN_NONZERO_EDITS', side, np.count_nonzero(np.concatenate(edits, axis=1), axis=1).tolist(), flush=True)
        outputs.append(np.concatenate(predictions, axis=1))
        print('SOURCE_V_IDENTITY_PREDICTED', side, scene, len(ids), flush=True)
    observations.save_npz(root / 'id-prediction.npz', ids=ids, rx=rx, day=day, side=side,
                          scenes=observations.SCENES, modes=method_modes(modes, doses, compare_aligned), predictions=np.stack(outputs))


def score(project, side, root, modes, split, doses, compare_aligned):
    ids, rx, day = panel(project, side, split)
    stored = observations.load_npz(root / 'id-prediction.npz')
    decisions = stored['predictions']
    expected = method_modes(modes, doses, compare_aligned)
    if (str(stored['side']) != side or tuple(stored['modes']) != expected
            or tuple(stored['scenes']) != observations.SCENES
            or not all(np.array_equal(stored[k], value) for k, value in (('ids', ids), ('rx', rx), ('day', day)))
            or decisions.shape != (len(observations.SCENES), len(expected), len(ids))
            or decisions.min() < 0 or decisions.max() >= CLASSES_PER_SIDE[side]):
        raise ValueError('Independent scoring requires a complete same-packet frozen matrix')
    labels = source_truth(project, side, ids, rx)
    hits = decisions == labels[None, None]
    results = {}
    controls = (*study.CONTROL, 'aligned_raw', 'aligned_front_only') if compare_aligned else study.CONTROL
    for i, method in enumerate(expected):
        result = dict(correct=hits[:, i].sum(1).tolist(), practical_total=int(hits[1:, i].sum()), controls={})
        for control in controls:
            j = expected.index(control)
            before, after = hits[:, j], hits[:, i]
            correct = ~before & after
            wrong = before & ~after
            result['controls'][control] = dict(improved=correct.sum(1).tolist(), degraded=wrong.sum(1).tolist(),
                paired_practical_delta=observations.paired((correct[1:].astype(float)-wrong[1:]).mean(0), rx))
        results[method] = result
    observations.write_json(root / 'id-score.json', dict(side=side, packets=len(ids), scenes=observations.SCENES,
                                                        results=results, layout='source V only', split=split))
    print('FROZEN_DEFAULT_HEAD_SOURCE_V_SCORE_COMPLETE', side, len(ids), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'smoke', 'predict', 'score'))
    parser.add_argument('side', choices=('wisig', 'lora'))
    parser.add_argument('project', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('--front', type=Path)
    parser.add_argument('--models', type=Path)
    parser.add_argument('--methods', nargs='+', default=list(study.recovery.METHODS))
    parser.add_argument('--batch', type=int, default=20)
    parser.add_argument('--split', choices=('first','second','fresh'), default='first')
    parser.add_argument('--doses', nargs='+', type=float, default=[1.])
    parser.add_argument('--compare-aligned', action='store_true')
    a = parser.parse_args()
    if any(not 0. < dose <= 1. for dose in a.doses) or len(set(method_modes(a.methods, a.doses))) != len(method_modes(a.methods, a.doses)):
        parser.error('Doses must lie in (0, 1] and give distinct frozen readout names')
    if a.compare_aligned and a.side != 'wisig':
        parser.error('The archived 24-point alignment comparison is defined for WiSig')
    if a.stage == 'prepare':
        prepare(a.project, a.side, a.root, a.front, a.split)
    elif a.stage == 'smoke':
        smoke(a.project, a.side, a.models, a.methods)
    elif a.stage == 'predict':
        predict(a.project, a.side, a.root, a.models, a.methods, a.batch, a.split, a.doses, a.compare_aligned)
    else:
        score(a.project, a.side, a.root, a.methods, a.split, a.doses, a.compare_aligned)


if __name__ == '__main__':
    main()
