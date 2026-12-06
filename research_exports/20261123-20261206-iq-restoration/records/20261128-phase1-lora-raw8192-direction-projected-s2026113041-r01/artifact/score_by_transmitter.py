"""Summarize additional transmitter strata after the formal LoRa score is complete."""

import json
from pathlib import Path
import zipfile

import numpy as np

from experiments.pamf_lora_main.data import label_ids, packet_indices, recording
from experiments.pamf_lora_main.w24_formal_score import LIMIT, TARGET, VIEWS, load_frozen, paired
from experiments.pamf_lora_main.w24_joint_pamf import FULL_CASES, formal_receipt


def main():
    root = Path(__file__).resolve().parent/'formal'
    primary = json.loads((root / 'scores' / 'scores.json').read_text(encoding='utf-8'))
    if not primary['truth_last'] or primary['status'] != 'ANALYZED':
        raise ValueError('Independent formal score must be complete')
    plans = {case: formal_receipt(case, root.parent.name) for case in FULL_CASES}
    predictions, _ = load_frozen(root/'predictions', ungated=True, observed_plans=plans)
    modes = plans[FULL_CASES[0]]['modes']
    archive_run = '20261128-phase1-lora-raw8192-frequency-quadrature-s2026113037-r01'
    archive_root = root.parents[1]/archive_run/'formal'
    archive_score = json.loads((archive_root/'scores'/'scores.json').read_bytes())
    if not archive_score['truth_last'] or archive_score['status'] != 'ANALYZED':
        raise ValueError('Previous paired study must have its own independent completed score')
    archive_plans = {case:formal_receipt(case,archive_run) for case in FULL_CASES}
    archived, _ = load_frozen(archive_root/'predictions',ungated=True,observed_plans=archive_plans)
    archive_modes = archive_plans[FULL_CASES[0]]['modes']
    if modes[:-2] != archive_modes[:-2] or any(not np.array_equal(matrix[:, :, :, :-2],
            archived[route][:, :, :, :-2]) for route,matrix in predictions.items()):
        raise ValueError('Archives have different physical observations or common frozen predictions')
    dataset = Path('F:/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers')
    labels = []
    with zipfile.ZipFile(dataset / 'multiple_receiver_test.zip') as archive:
        for i, rx in enumerate(TARGET):
            with recording(archive, f'{rx}_test.h5', root) as capture:
                labels.append(label_ids(capture, LIMIT)[packet_indices(LIMIT, i)])
    labels = np.stack(labels)
    summary, archive_contrasts = {}, {}
    for route, matrix in predictions.items():
        correct = matrix[:, :, 0] == labels[:, None, None, :]
        expected = [[primary['readouts'][route][m]['2026092702']['correct_by_scene'][view] for view in VIEWS]
                    for m in modes]
        if not np.array_equal(correct.sum(axis=(0, 3)).T, expected):
            raise ValueError('Transmitter grouping does not reconcile to the primary score')
        archive_hit = archived[route][:, :, 0] == labels[:, None, None, :]
        expected_archive = [[archive_score['readouts'][route][m]['2026092702']['correct_by_scene'][view]
                             for view in VIEWS] for m in archive_modes]
        if not np.array_equal(archive_hit.sum(axis=(0,3)).T,expected_archive):
            raise ValueError('Archive scores do not reconcile to their source rows')
        archive_contrasts[route] = {
            f'{name}_vs_{archived_name}':paired(
                (correct[:, :, modes.index(name)] - archive_hit[:, :, archive_modes.index(archived_name)].astype(np.int16))[:, :, None],
                (2026092702,))['2026092702']
            for name in modes[-2:] for archived_name in archive_modes[-2:]
        }
        summary[route] = {}
        for tx in range(10):
            physical = labels == tx
            hit = correct.transpose(0, 3, 1, 2)[physical]
            delta = hit[:, :, -1:].astype(np.int8) - hit[:, :, :-1]
            summary[route][str(tx + 31)] = {
                'physical': int(physical.sum()),
                'correct': {m: dict(zip(VIEWS, hit[:, :, i].sum(0).tolist(), strict=True))
                            for i, m in enumerate(modes)},
                'paired_six': {m: {'repairs': int((delta[:, 1:, i] > 0).sum()),
                                   'harms': int((delta[:, 1:, i] < 0).sum())}
                               for i, m in enumerate(modes[:-1])},
            }
    with (root / 'scores' / 'by_transmitter.json').open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    with (root/'scores'/'archived_frequency_pairs.json').open('x',encoding='utf-8') as stream:
        json.dump(dict(previous_run=archive_run,current_run=root.parent.name,truth_last=True,
                       common_baselines_exact=True,contrasts=archive_contrasts),stream,ensure_ascii=False,indent=2)


if __name__ == '__main__':
    main()
