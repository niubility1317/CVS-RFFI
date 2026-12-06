"""Score feedback directly against terminal on matched frozen packet predictions."""

import argparse
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_jointfailure_formal as formal
from experiments.pamf_lora_main import shared_jointfailure_formal_score as previous
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_phase_feedback_train import run_id
from experiments.pamf_lora_main.w24_native_full import TARGET


MODES = ('terminal', 'feedback')
LORA_EXPOSURE = dict(receiver='b200_2', positions_start=0, positions_end_exclusive=1200)
WISIG_READER_RUN = '20261027-phase1-pamf-repl-shuffled-views-m16-r02'
WISIG_OBSERVATIONS = '20261123-phase1-wisig-r69-paired-main-m6-r01'
EXPOSURE = {
    'lora': 'Historical Full was exposed. The development-excluded subset omits recorded b200_2 positions 0..1199.',
    'wisig': 'Historical Main and truth were exposed. The development-excluded subset omits recorded shared-pilot cross_rx IDs.',
}


def aligned_pair(terminal_root, feedback_root, *, project=None):
    """Validate both datasets and arms before returning aligned candidate columns."""
    terminal_root, feedback_root = Path(terminal_root), Path(feedback_root)
    if terminal_root.resolve() == feedback_root.resolve():
        raise ValueError('Distinct terminal and feedback prediction roots required')
    roots = (terminal_root, feedback_root)
    for root in roots:
        previous.require_all_frozen(root)
    saved_parent = formal.PARENT
    try:
        for variant, root in zip(MODES, roots, strict=True):
            formal.PARENT = run_id(variant, 'train')
            previous.validate_local(root)
    finally:
        formal.PARENT = saved_parent
    for root in roots:
        if read(root / 'lora' / 'complete.json').get('count_per_receiver') != formal.LORA_N:
            raise ValueError('Wrong LoRa physical position count')

    paired, ids = {'lora': {}, 'wisig': {}}, {}
    cfg = None
    if project is not None:
        cfg = read(project / 'runs' / WISIG_READER_RUN / 'configs' /
                   'predict__main_split-repl-shuffled_time-3view-s2026092701.json')
    for dataset, partitions in (('lora', TARGET), ('wisig', formal.SPLITS)):
        for partition in partitions:
            folders = [root / dataset / partition for root in roots]
            if dataset == 'wisig':
                terminal_ids, feedback_ids = [
                    np.load(folder / 'ids.npy', allow_pickle=False) for folder in folders]
                if not np.array_equal(terminal_ids, feedback_ids):
                    raise ValueError(f'WiSig physical ID order differs for {partition}')
                if cfg is not None:
                    observed = project / 'runs' / WISIG_OBSERVATIONS / 'full_views' / partition
                    _, registered_ids, _ = formal.handle(observed, cfg['classes'])
                    if not np.array_equal(terminal_ids, registered_ids):
                        raise ValueError(f'WiSig physical IDs differ from the registered {partition}')
                ids[partition] = terminal_ids

            views = []
            for view in formal.VIEWS:
                terminal, feedback = [
                    np.load(folder / f'{view}.npy', allow_pickle=False) for folder in folders]
                if not np.array_equal(terminal[:-1], feedback[:-1]):
                    raise ValueError(f'Frozen controls differ for {dataset}/{partition}/{view}')
                views.append(np.stack((terminal[-1], feedback[-1])))
            paired[dataset][partition] = np.stack(views)
    return paired, ids


def pair_results(dataset, predictions, labels, receivers, days, heldout):
    """Keep the same paired bootstrap and subgroup grain as the formal scorer."""
    if heldout.shape != labels.shape or heldout.dtype != np.bool_ or not heldout.any():
        raise ValueError('Nonempty registered development-excluded subset required')
    results = {
        'all_registered': summarize(predictions, labels, receivers, days, MODES),
        'development_excluded': summarize(
            predictions[:, :, heldout], labels[heldout], receivers[heldout], days[heldout], MODES),
    }
    return dict(status='ANALYZED', dataset=dataset, truth_last=True, modes=list(MODES),
                comparison='feedback minus terminal', positive_net='more correct with feedback',
                arms={arm: dict(candidate=run_id(arm, 'train'), formal_run=run_id(arm, 'formal'))
                      for arm in MODES},
                matched_fixed_controls=list(formal.modes_for(dataset)[:-1]),
                prior_exposure=EXPOSURE[dataset],
                exposure_scope='Development exclusion is a sensitivity analysis, not a new holdout.',
                target_feedback_to_weights=False, results=results)


def lora_labels(dataset):
    from experiments.pamf_lora_main.data import label_ids, packet_indices, recording

    count = formal.LORA_N
    labels = []
    with tempfile.TemporaryDirectory(prefix='unified_phase_lora_pair_truth_') as scratch:
        with zipfile.ZipFile(dataset / 'multiple_receiver_test.zip') as archive:
            for location, receiver in enumerate(TARGET):
                with recording(archive, f'{receiver}_test.h5', Path(scratch)) as capture:
                    labels.append(label_ids(capture, count)[packet_indices(count, location)])
    return np.concatenate(labels), np.repeat(np.asarray(TARGET), count)


def wisig_labels(project, ids):
    cfg = read(project / 'runs' / WISIG_READER_RUN / 'configs' /
               'score__main_split-repl-shuffled_time-3view-s2026092701.json')
    labels, receivers, days = [], [], []
    for split in formal.SPLITS:
        truth = read(Path(cfg['tests'][split]['truth']))
        rows = [truth[str(item)] for item in ids[split]]
        labels.append(np.asarray([row['label'] for row in rows], dtype=np.int64))
        receivers.append(np.asarray([str(row['receiver']) for row in rows]))
        days.append(np.asarray([str(row['day']) for row in rows]))
    return np.concatenate(labels), np.concatenate(receivers), np.concatenate(days)


def score(action, terminal_root, feedback_root, exposure_file, output, *, dataset=None, project=None):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Independent truth-side scoring must be CPU-only')
    if action not in ('lora', 'wisig') or (action == 'lora' and dataset is None) or (
            action == 'wisig' and project is None):
        raise ValueError('Use the registered local LoRa or N607 WiSig truth side')
    if output.exists():
        raise FileExistsError(output)
    paired, ids = aligned_pair(terminal_root, feedback_root, project=project)
    exposure = read(exposure_file)
    predictions = np.concatenate(list(paired[action].values()), axis=2)
    if action == 'lora':
        if exposure['lora'] != LORA_EXPOSURE:
            raise ValueError('LoRa exclusion does not match preregistered range')
        heldout = np.ones((len(TARGET), formal.LORA_N), dtype=bool)
        heldout[TARGET.index('b200_2'), :LORA_EXPOSURE['positions_end_exclusive']] = False
        labels, receivers = lora_labels(dataset)
        days = np.full(len(labels), 'date_unavailable')
        heldout = heldout.reshape(-1)
    else:
        heldout = np.concatenate([
            formal.exposure_mask(ids[split], set(exposure['wisig_cross_rx_ids']))
            if split == 'cross_rx' else np.ones(count, dtype=bool)
            for split, count in formal.SPLITS.items()
        ])
        labels, receivers, days = wisig_labels(project, ids)
    result = pair_results(action, predictions, labels, receivers, days, heldout)
    output.mkdir(parents=True, exist_ok=False)
    write(output / 'scores.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for action, input_path in (('lora', 'dataset'), ('wisig', 'project')):
        command = actions.add_parser(action)
        for field in ('terminal-root', 'feedback-root', 'exposure-file', 'output', input_path):
            command.add_argument('--' + field, type=Path, required=True)
    score(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
