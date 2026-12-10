"""Post-fit source audit of the primary branch, with a separate truth-side reader."""

import argparse
from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import torch


def load_study(project, release):
    root = project / 'releases'
    r168 = root / '20261207-diagnostic-r168-branch-prefix-lora-wisig-s2026120744-r01-release'
    r98 = root / '20261206-phase1-shared-clean-teacher-lora-wisig-s2026120541-r98-release'
    reader = root / '20261125-phase1-wisig-native-fir-source-m4-r01-release'
    sys.path[:0] = [str(p) for p in (release, r168, r168/'code', r98, r98/'code', reader)]
    package = 'experiments.pamf_lora_main'
    for name in ('experiments', package, 'experiments.cric_dura_comparison',
                 'experiments.pamf_unrolled_restore'):
        item = import_module(name)
        item.__path__ = list(item.__path__)
    import_module(package).__path__.insert(0, str(release/'experiments'/'pamf_lora_main'))
    return import_module(package + '.packet_same_domain_dual')


@torch.inference_mode()
def predict(study, project, side, root, batch):
    model, _, _, _ = study.restore_model(project, side, root/'models', 'joint')
    recognize = study.identity.reader(project, side)
    for panel in range(2):
        previous, ids, rx, day, _ = study.retained_panel(project, side, panel)
        expected = study.bench.load_npz(root/f'panel{panel}'/'predictions.npz')
        result = []
        for scene in study.bench.SCENES:
            source = study.bench.load_npz(previous/f'{scene}.npz')
            if any(not np.array_equal(source[k], v) for k, v in zip(('ids','rx','day'), (ids,rx,day))):
                raise ValueError('Source panel changed')
            row = []
            for start in range(0, len(ids), batch):
                signal = study.io.arr_tensor(source['raw'][start:start+batch], 'cuda:0')
                if side == 'wisig':
                    primary = study.dura_forward(model.dura, signal)[1]
                else:
                    primary = study.lora_gain(model.gain, signal)[1]
                logits = recognize(primary)
                if not bool(logits.isfinite().all()):
                    raise ValueError('Nonfinite primary-only prediction')
                row.extend(logits.argmax(1).tolist())
            result.append(row)
        predictions = np.asarray(result, dtype=np.int16)
        if expected['predictions'][:, 0].shape != predictions.shape:
            raise ValueError('Prediction coverage changed')
        study.bench.save_npz(root/'audit'/f'panel{panel}.npz', side=side, ids=ids, rx=rx, day=day,
                             predictions=predictions)
        print('AUDIT_SOURCE_PRIMARY_FROZEN', side, panel, flush=True)


def score(study, project, side, root):
    sides = []
    for panel in range(2):
        _, ids, rx, day, _ = study.retained_panel(project, side, panel)
        saved = study.bench.load_npz(root/'audit'/f'panel{panel}.npz')
        stable = study.bench.load_npz(root/f'panel{panel}'/'predictions.npz')
        p = saved['predictions']
        if (str(saved['side']) != side or p.shape != (7, len(ids)) or
                any(not np.array_equal(saved[k], v) for k, v in zip(('ids','rx','day'), (ids,rx,day)))):
            raise ValueError('Audit source prediction mismatch')
        pred = np.stack((stable['predictions'][:, 0], p, stable['predictions'][:, -1]))
        sides.append((ids, rx, pred))
    matched = [p == study.identity.source_truth(project,side,ids,rx)[None,None,:]
               for ids,rx,p in sides]
    original, primary, final = np.concatenate(matched, axis=-1)
    rx = np.concatenate([r for _,r,_ in sides])
    m = np.ones_like(original[1:])
    study.bench.write_json(root/'audit'/'combined.json', dict(
        side=side, views=study.bench.SCENES, n=len(rx),
        original=original.sum(-1).tolist(), primary=primary.sum(-1).tolist(),
        final=final.sum(-1).tolist(),
        primary_vs_original=study.packet.pair_summary(primary[1:], original[1:], m, rx),
        final_vs_primary=study.packet.pair_summary(final[1:], primary[1:], m, rx)))
    print('AUDIT_SOURCE_PRIMARY_INDEPENDENT_SCORE', side, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['predict', 'score'])
    parser.add_argument('side', choices=['wisig', 'lora'])
    parser.add_argument('project', type=Path)
    parser.add_argument('release', type=Path)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    audit = load_study(args.project, args.release)
    if args.mode == 'predict':
        predict(audit, args.project, args.side, args.run, 60 if args.side == 'wisig' else 16)
    else:
        score(audit, args.project, args.side, args.run)
