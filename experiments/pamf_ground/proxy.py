"""Paired ground trials only. Five enrolled devices and one rotating proxy unknown."""
import numpy as np
import torch
from experiments.pamf_phase2_practical.io import require

ARMS = ('open_mean', 'open_tail')


def risk(pair_loss, arm):
    if arm == 'open_mean':
        return pair_loss.mean()
    require(arm == 'open_tail', 'Invalid training arm')
    # Pool within an episode, never across test examples. Exactly 150/750 pairs.
    values = pair_loss.flatten()
    return .5 * (values.mean() + values.topk(values.numel() // 5).values.mean())


def trials(z):
    """For each enrollment domain, probe a different RX AND day. No reuse of probe as support."""
    require(z.ndim == 4 and z.shape[:2] == (15, 6) and z.shape[2] > 5
            and np.isfinite(z).all(), 'Invalid source validation features')
    centers = z[:, :, :5].mean(2)
    centers /= np.linalg.norm(centers, axis=-1, keepdims=True).clip(min=1e-10)
    domain = [3*((r+1) % 5) + (d+1) % 3 for r in range(5) for d in range(3)]
    cosine = np.einsum('nijd,nkd->nijk', z[domain, :, 5:], centers)
    tx = np.arange(6)
    out = []
    for u in tx:
        pool = tx[tx != u]
        s = cosine[..., pool]
        best = s.max(-1)
        hit = pool[s.argmax(-1)] == tx[None, :, None]
        out.append((best[:, pool], best[:, u], hit[:, pool]))
    return out


def calibrate(z):
    """From L_s only. Reject at most 10% known and lose <=2pp correct on that calibration set."""
    folds = trials(z)
    known = np.stack([k for k, _, _ in folds]).ravel()
    hit = np.stack([h for _, _, h in folds]).ravel()
    require(hit.any(), 'No correct calibration claims')
    limit = min(len(known)//50, int(hit.sum())-1)
    return float(min(np.sort(known)[len(known)//10], np.sort(known[hit])[limit]))


def metrics(k, u, hit, threshold):
    # Uniform probe counts per device. Midranks give half credit for tied comparisons.
    known, unknown, correct = k.ravel(), np.sort(u.ravel()), hit.ravel()
    ranks = (unknown.searchsorted(known, 'left') + unknown.searchsorted(known, 'right')) / (2*len(unknown))
    accepted = known >= threshold
    a = (correct & accepted).mean()
    r = (unknown < threshold).mean()
    # At FAR <= 10%, ties at the first excluded score are excluded as a group.
    cut = unknown[-1-len(unknown)//10]
    return dict(auc=float(ranks.mean()), oscr=float((ranks*correct).mean()),
                correct_at_far10=float((correct & (known > cut)).mean()), B=float(correct.mean()),
                A=float(a), C=float(accepted.mean()), R=float(r), W=float((~correct & accepted).mean()),
                loss=float((correct & ~accepted).mean()), H=float(2*a*r/(a+r)) if a+r else 0.)


def evaluate(z, threshold):
    folds = trials(z)
    rows = [metrics(*tr, threshold) for tr in folds]
    def mean(group):
        return {name: float(np.mean([row[name] for row in group])) for name in group[0]}
    # Index by the actual probe RX/day, not the enrollment domain.
    by_domain = {str(3*((d//3+1)%5)+(d%3+1)%3): mean([
        metrics(k[d], u[d], h[d], threshold) for k, u, h in folds]) for d in range(15)}
    return dict(samples=int(np.prod(z.shape[:3])), probes=90*(z.shape[2]-5),
                threshold=threshold, by_held_tx=rows, by_domain=by_domain, **mean(rows))


@torch.no_grad()
def embed(net, h):
    from experiments.pamf_phase2_practical.fast_transfer import to_numpy
    z = torch.cat([net(batch) for batch in h.reshape(-1,136,45).split(128)])
    return to_numpy(z, np.float64).reshape(15,6,-1,64)


def audit(net, reader, files, c, device, training, helpers):
    source_rows, traces, practical, read = helpers
    thresholds = [calibrate(embed(net, h)) for h in training]
    x, order, rx, day = source_rows(files, c, 'V')
    ix = order[:, :, :40].ravel()
    mix = read('configs/pamf_phase2_practical_mixture_20261028.json')
    records = {}
    for scene in ['clean'] + [s['id'] for s in mix['scenarios']]:
        iq = (np.array(x[ix], dtype='f') if scene == 'clean' else
              practical(x, ix, rx, day, c['role_ids']['V'], aligned=True, scenario=scene))
        h = traces(reader, iq, False, device, compare=True)
        row = evaluate(embed(net, h), thresholds[int(scene != 'clean')])
        row.update(default_logit_max_abs_change=0.)
        records[scene] = row
        print('PROXY_EVAL', scene, row['auc'], row['oscr'], row['A'], row['R'], flush=True)
    return records
