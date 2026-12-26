"""Score-side paired-view and separate-transmission similarity on the sealed RX8 set."""
import csv
import json
import sys

import numpy as np
from scipy.stats import rankdata
import torch

from experiments.osr.train_fusion import paired_bank, sample
from experiments.osr.twins import Extract
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def compare(score, pos, neg):
    a, b = score[pos], score[neg]
    ranks = rankdata(np.r_[a, b])
    auc = (ranks[:len(a)].mean() - (len(a) + 1) / 2) / len(b)
    return len(a), len(b), a.mean(), b.mean(), auc


def main():
    cfg, rt, root = runtime('configs/osr_twins.json')
    assert json.loads((root / 'summary/status.json').read_text())['complete']
    src = root.parent / cfg['source_bank'] / 'cache'
    (raw, restored), labels = paired_bank(src, 'L', cfg, rt)
    _, outside = paired_bank(src, 'OE', cfg, rt)
    ix, _ = sample(labels, outside, np.random.default_rng(cfg['pair_seed']))
    ix = ix[(labels['rx_i'][ix] == 8) & (labels['day_i'][ix] != 1)]
    folder = root / 'source-paired'
    assert len(ix) == 288 and np.array_equal(np.load(src / 'L/ids.npy')[ix],
                                             np.load(folder / 'known.npz')['ids'])
    torch.set_num_threads(1)
    z = Extract(folder, 'cpu').representations(raw[ix], restored[ix]).reshape(288, 2, 5, 48)
    same_day, same_tx = [np.equal.outer(labels[k][ix], labels[k][ix]) for k in ('day_i', 'y')]
    upper = np.triu(np.ones_like(same_tx), 1)
    w = csv.writer(sys.stdout, lineterminator='\n')
    w.writerow(['network', 'score', 'contrast', 'positive', 'negative', 'mean_pos', 'mean_neg', 'auc'])
    for j, name in enumerate(('known', 'mixed')):
        x = z[:, j].astype(float)
        paired = (x[:, 0] @ x[:, 3].T + x[:, 1] @ x[:, 2].T) / 2
        paired = (paired + paired.T) / 2
        w.writerow([name, 'complement', 'packet_vs_same_tx_day',
                    *compare(paired, np.eye(len(ix), dtype=bool), upper & same_tx & same_day)])
        for feat, sim in [('complement', paired), ('mean', x[:, 4] @ x[:, 4].T)]:
            for condition, mask in [('within_day', same_day), ('between_days', ~same_day)]:
                w.writerow([name, feat, condition,
                            *compare(sim, upper & same_tx & mask, upper & ~same_tx & mask)])


if __name__ == '__main__':
    main()
