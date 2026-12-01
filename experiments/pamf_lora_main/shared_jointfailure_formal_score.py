"""Independent truth-last scoring of the complete joint restoration matrix."""
import argparse
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_jointfailure_formal as formal
from experiments.pamf_lora_main.shared_formal_score_core import summarize


def require_all_frozen(root):
    try:
        state = read(root/'state.json')
    except (FileNotFoundError, ValueError) as error:
        raise ValueError('Truth closed until both datasets freeze') from error
    if state.get('status') != 'ALL_FORMAL_PREDICTIONS_FROZEN' or state.get('target_truth_read') is not False:
        raise ValueError('Truth closed until both datasets freeze')


def validate_local(root):
    from experiments.pamf_lora_main.w24_native_full import TARGET
    require_all_frozen(root)
    lora, wisig = read(root/'lora'/'complete.json'), read(root/'wisig'/'complete.json')
    if (lora.get('status') != 'PREDICTIONS_FROZEN' or lora.get('receivers') != list(TARGET) or
            lora.get('views') != list(formal.VIEWS) or lora.get('modes') != list(formal.modes_for('lora')) or
            lora.get('truth_read') is not False or lora.get('candidate') != formal.PARENT):
        raise ValueError('Incomplete LoRa prediction manifest')
    if (wisig.get('status') != 'PREDICTIONS_FROZEN' or wisig.get('splits') != formal.SPLITS or
            wisig.get('views') != list(formal.VIEWS) or wisig.get('modes') != list(formal.modes_for('wisig')) or
            wisig.get('truth_read') is not False or wisig.get('candidate') != formal.PARENT):
        raise ValueError('Incomplete WiSig prediction manifest')
    for rx in TARGET:
        rows = {view: np.load(root/'lora'/rx/(view+'.npy'), allow_pickle=False) for view in formal.VIEWS}
        formal.validate_matrix(rows, formal.VIEWS, count=formal.LORA_N, classes=10)
    seen = set()
    for split, count in formal.SPLITS.items():
        ids = np.load(root/'wisig'/split/'ids.npy', allow_pickle=False)
        if ids.shape != (count,) or len(set(ids.tolist())) != count or seen.intersection(ids.tolist()):
            raise ValueError('Incomplete or duplicate WiSig physical IDs')
        seen.update(ids.tolist())
        rows = {view: np.load(root/'wisig'/split/(view+'.npy'), allow_pickle=False) for view in formal.VIEWS}
        formal.validate_matrix(rows, formal.VIEWS, count=count, classes=6)


def verdict(summary, modes):
    readings = summary['overall']['readouts']
    metrics = {'six_scene': lambda row: row['six_scene_accuracy_percent'],
               'practical_low_urban': lambda row: row['practical_low_urban']['accuracy_percent'],
               'clean': lambda row: row['clean']['accuracy_percent']}
    result = {}
    for name, get in metrics.items():
        candidate = get(readings[modes[-1]])
        comparator = max(get(readings[mode]) for mode in modes[:-1])
        result[name] = dict(candidate=candidate, highest_available_control=comparator,
                            difference_pp=candidate-comparator, meets=candidate >= comparator)
    return dict(metrics=result, meets_available_controls=all(row['meets'] for row in result.values()))


def results(dataset, predictions, labels, receivers, days, heldout, modes, exposure):
    if not heldout.any():
        raise ValueError('Empty development-excluded subset')
    out = {}
    for name, mask in (('all_registered', np.ones(len(labels), bool)), ('development_excluded', heldout)):
        values = summarize(predictions[:, :, mask], labels[mask], receivers[mask], days[mask], modes)
        values['acceptance'] = verdict(values, modes)
        out[name] = values
    return dict(status='ANALYZED', dataset=dataset, truth_last=True, modes=list(modes),
                candidate=formal.PARENT, results=out, prior_exposure=exposure,
                limitations=['LoRa original fixed DURA v1 checkpoint under LoRa contract unavailable'] if dataset == 'lora' else [],
                target_feedback_to_weights=False)


def lora_heldout(receivers, exposure):
    first = dict(receiver='b200_2',positions_start=0,positions_end_exclusive=1200)
    if exposure['lora'] != first:
        raise ValueError('LoRa exclusion does not match preregistered range')
    keep = {rx:np.ones(formal.LORA_N,dtype=bool) for rx in receivers}
    for item in (first,*exposure.get('lora_additional', [])):
        rx,start,end = (item[k] for k in ('receiver','positions_start','positions_end_exclusive'))
        if rx not in keep or type(start) is not int or type(end) is not int or not 0<=start<end<=formal.LORA_N:
            raise ValueError('Invalid recorded LoRa development positions')
        keep[rx][start:end] = False
    return keep


def score_lora(root, dataset, exposure_file, output):
    from experiments.pamf_lora_main.w24_native_full import TARGET
    from experiments.pamf_lora_main.data import label_ids, packet_indices, recording
    validate_local(root)
    exposure = read(exposure_file)
    keep = lora_heldout(TARGET,exposure)
    predictions, labels, receivers = [], [], []
    with tempfile.TemporaryDirectory(prefix='formal_lora_truth_') as scratch:
        with zipfile.ZipFile(dataset/'multiple_receiver_test.zip') as archive:
            for i, rx in enumerate(TARGET):
                with recording(archive, f'{rx}_test.h5', Path(scratch)) as capture:
                    labels.append(label_ids(capture, formal.LORA_N)[packet_indices(formal.LORA_N, i)])
                predictions.append(np.stack([np.load(root/'lora'/rx/(view+'.npy'), allow_pickle=False)
                                             for view in formal.VIEWS]))
                receivers.extend([rx]*formal.LORA_N)
    labels = np.concatenate(labels)
    matrix = np.concatenate(predictions, axis=2)
    rx = np.asarray(receivers)
    scope = ('Historical Full and the explicitly registered development receiver/position ranges were exposed.'
             if exposure.get('lora_additional') else 'Historical Full and this task\'s b200_2 positions 0..1199 were exposed.')
    result = results('lora',matrix,labels,rx,np.full(len(labels),'date_unavailable'),np.concatenate(list(keep.values())),
                     formal.modes_for('lora'),scope)
    output.mkdir(parents=True, exist_ok=False)
    write(output/'scores.json', result)


def score_wisig(root, project, exposure_file, output):
    require_all_frozen(root)
    formal.verify_complete(root, project)
    exposure = read(exposure_file)
    excluded = {'cross_rx': set(exposure['wisig_cross_rx_ids']),
                'cross_both': set(exposure.get('wisig_cross_both_ids', ()))}
    cfg = read(project/'runs'/'20261027-phase1-pamf-repl-shuffled-views-m16-r02'/'configs'/
               'score__main_split-repl-shuffled_time-3view-s2026092701.json')
    matrices, labels, receivers, days, keep = [], [], [], [], []
    for split, count in formal.SPLITS.items():
        ids = np.load(root/'wisig'/split/'ids.npy', allow_pickle=False)
        truth = read(Path(cfg['tests'][split]['truth']))
        rows = [truth[str(item)] for item in ids]
        labels.append(np.asarray([row['label'] for row in rows], dtype=np.int64))
        receivers.append(np.asarray([str(row['receiver']) for row in rows]))
        days.append(np.asarray([str(row['day']) for row in rows]))
        keep.append(formal.exposure_mask(ids, excluded[split]))
        matrices.append(np.stack([np.load(root/'wisig'/split/(view+'.npy'), allow_pickle=False) for view in formal.VIEWS]))
    result = results('wisig', np.concatenate(matrices, axis=2), np.concatenate(labels), np.concatenate(receivers),
        np.concatenate(days), np.concatenate(keep), formal.modes_for('wisig'),
        'Historical Main and truth were exposed; prior shared pilot physical IDs are excluded in the subset.')
    output.mkdir(parents=True, exist_ok=False)
    write(output/'scores.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    lora = actions.add_parser('lora')
    for field in ('root','dataset','exposure-file','output'):
        lora.add_argument('--'+field, type=Path, required=True)
    wisig = actions.add_parser('wisig')
    for field in ('root','project','exposure-file','output'):
        wisig.add_argument('--'+field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    (score_lora if action == 'lora' else score_wisig)(**args)
