"""Score-side only. Identity diagnostics and device-paired uncertainty for frozen margins."""
import numpy as np

from experiments.pamf_phase2_practical.io import write, require
from .pamf_fingerprint import ARMS, FEATURES, PRIMARY
from .score import macro


def device_pairs(scores, y, n):
    blocks = [scores[y == i] for i in range(int(y.max())+1)]
    pairs = np.empty((n, len(blocks)-n, scores.shape[1]))
    for i, a in enumerate(blocks[:n]):
        for j, b in enumerate(blocks[n:]):
            delta = a[:, None, :] - b[None, :, :]
            pairs[i,j] = ((delta > 0) + .5*(delta == 0)).mean(axis=(0, 1))
    return pairs


def diagnose(root, cfg, ids, y, results):
    rng = np.random.default_rng(20261227)
    transfer, paired, overlaps = [], [], []
    for n in cfg['stages']:
        pred, scores = results['practical', n]
        with np.load(root/'osr'/f'pred-{n}.npz', allow_pickle=False) as f:
            require(np.array_equal(f['ids'], ids), 'Unpaired fingerprints')
            z = f['predictive'][:, 6:]
        winners = z.argmax(2)
        for j, name in enumerate(FEATURES):
            for role, mask in [('old', y < 6), ('added', (y >= 6) & (y < n))]:
                if not mask.any():
                    continue
                transfer.append(dict(n=n, feature=name, role=role,
                    top1=macro(y,mask,winners[:,j]==y),
                    hit_given_miss=macro(y,mask & (pred!=y),winners[:,j]==y),
                    r88=macro(y,mask,pred==y)))
        for i in range(8, 11):
            for j in range(i+1, 11):
                overlaps.append(dict(n=n, first=FEATURES[i], second=FEATURES[j],
                    error_both=macro(y,y<n,(winners[:,i]!=y)&(winners[:,j]!=y)),
                    same_winner=macro(y,y<n,winners[:,i]==winners[:,j]),
                    same_wrong=macro(y,y<n,(winners[:,i]==winners[:,j])&(winners[:,i]!=y))))
        pairs = device_pairs(scores, y, n)
        u = pairs.shape[1]
        left = rng.multinomial(n, np.ones(n)/n, size=10000)/n
        right = rng.multinomial(u, np.ones(u)/u, size=10000)/u
        for a, b in [(PRIMARY, 'linear_link'), (PRIMARY, 'fp_static'),
                     ('fp_member','fp_claim'), ('extended','linear_link'),
                     ('residual','head'), ('residual','native'),
                     ('split','native'), ('res_sig','residual'), ('res_sig_pa','res_sig')]:
            delta = pairs[:,:,ARMS.index(a)] - pairs[:,:,ARMS.index(b)]
            boot = ((left @ delta)*right).sum(1)
            lo, hi = np.quantile(boot, [.025,.975])
            paired.append(dict(n=n, arm=a, reference=b, delta=float(delta.mean()),
                               lo=float(lo), hi=float(hi)))
    for name, rows in [('transfer',transfer), ('sig_overlap',overlaps), ('paired_auc',paired)]:
        write(root/'summary'/(name+'.json'),rows)
