from pathlib import Path
import csv
import numpy as np

from experiments.osr.frames import State, templates, distances, FEATURES


def report(root, dest):
    rows = []
    for f in sorted(root.glob('*/*/state-*.npz')):
        s = State.load(f)
        if len(s.sizes)==1:
            continue
        nc = s.sizes[-2]
        z = s.x.astype(float)
        trials, own, rank = [], [], []
        for i in range(5):
            mu, scale = templates(np.delete(z, i, axis=1))
            d = distances(z[nc:, i], mu, 4)/scale
            j = np.arange(len(z)-nc)
            trials.append(d[:, nc:].min(axis=1))
            own.append(d[j, j+nc])
            rank.append(d[:, :nc].min(axis=1) > d[:, nc:].min(axis=1))
        for i, label in enumerate(FEATURES):
            best = np.concatenate(trials)[:, i]
            true = np.concatenate(own)[:, i]
            rows.append(dict(dataset=f.parents[1].name, rx=f.parent.name, n=len(z), feature=label,
                             attempts=len(best), gate=s.cuts[-1, 2, i], threshold=s.cuts[-1, 1, i],
                             eligible=int((best<=s.cuts[-1, 2, i]).sum()),
                             best_true_median=np.median(true), best_batch_median=np.median(best),
                             better=int(np.concatenate(rank)[:, i].sum())))
    with dest.open('x', encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__=='__main__':
    import sys
    report(*map(Path,sys.argv[1:]))
