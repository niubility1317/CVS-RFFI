"""Summarize additional transmitter strata after the formal LoRa score is complete."""

import json
from pathlib import Path
import zipfile

import numpy as np

from experiments.pamf_lora_main.data import label_ids, packet_indices, recording
from experiments.pamf_lora_main.w24_formal_score import LIMIT, TARGET, VIEWS, load_frozen
from experiments.pamf_lora_main.w24_joint_pamf import FULL_CASES
from experiments.pamf_lora_main.w24_native_paired_full import formal_receipt


def main():
    root = Path(__file__).resolve().parent/'formal'
    primary = json.loads((root / 'scores' / 'scores.json').read_text(encoding='utf-8'))
    if not primary['truth_last'] or primary['status'] != 'ANALYZED':
        raise ValueError('Independent formal score must be complete')
    plans = {case: formal_receipt(case, root.parent.name) for case in FULL_CASES}
    predictions, _ = load_frozen(root/'predictions', ungated=True, observed_plans=plans)
    modes = plans[FULL_CASES[0]]['modes']
    dataset = Path('F:/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers')
    labels = []
    with zipfile.ZipFile(dataset / 'multiple_receiver_test.zip') as archive:
        for i, rx in enumerate(TARGET):
            with recording(archive, f'{rx}_test.h5', root) as capture:
                labels.append(label_ids(capture, LIMIT)[packet_indices(LIMIT, i)])
    labels = np.stack(labels)
    summary = {}
    for route, matrix in predictions.items():
        correct = matrix[:, :, 0] == labels[:, None, None, :]
        expected = [[primary['readouts'][route][m]['2026092702']['correct_by_scene'][view] for view in VIEWS]
                    for m in modes]
        if not np.array_equal(correct.sum(axis=(0, 3)).T, expected):
            raise ValueError('Transmitter grouping does not reconcile to the primary score')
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


if __name__ == '__main__':
    main()
