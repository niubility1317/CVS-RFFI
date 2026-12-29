"""Balanced source episodes. No learned verifier, no optimization on V."""
from itertools import combinations
import numpy as np


def unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True).clip(min=1e-12)


def mixed_references(e):
    # Five distinct cells, all four seen RXs, two non-probe days. Eight rotations
    # use every (cell, physical support index) once, as in the single-domain design.
    if not 12<=e<15:
        raise ValueError('Expected RX8 probe domain')
    eligible=[d for d in range(12) if d%3!=e%3]
    ring=[eligible[j] for j in (0,3,4,7,1,2,5,6)]
    return [(ring+ring)[i:i+5] for i in range(8)]


def three_references(e):
    # All contiguous windows of five cells span 3 RXs and both non-probe dates.
    if not 0<=e<15:
        raise ValueError('Invalid source probe domain')
    eligible=[d for d in range(12) if d//3!=e//3 and d%3!=e%3]
    return [(eligible+eligible)[i:i+5] for i in range(len(eligible))]


def paired_scores(z, *, held_rx=False, mixed=False):
    if z.ndim != 4 or z.shape[0] not in (12,15) or z.shape[2] <= 5 or not np.isfinite(z).all():
        raise ValueError("Invalid source grid")
    z = unit(z.astype(np.float64))
    if mixed:
        if not held_rx or len(z)!=15:
            raise ValueError('Mixed references require the held receiver')
        for e in range(12,15):
            for i,domains in enumerate(three_references(e) if mixed==3 else mixed_references(e)):
                ref=unit(z[domains,:,np.arange(5),:].mean(0))
                yield i,e,z[e,:,5:] @ ref.T
        return
    center = unit(z[:,:,:5].mean(2))
    for d in range(12 if held_rx else len(z)):
        for e in range(12 if held_rx else 0,len(z)):
            if d//3 != e//3 and d%3 != e%3:
                yield d, e, z[e,:,5:] @ center[d].T


def threshold(z):
    # Only the actual training identities. Equal-sized cells give equal TX weights.
    genuine = np.concatenate([np.diagonal(s, axis1=0, axis2=2).ravel()
                              for _,_,s in paired_scores(z)])
    return float(np.sort(genuine)[len(genuine)//20])


def ranking(k,u,hit):
    k, u, hit = k.ravel(), np.sort(u.ravel()), hit.ravel()
    wins = (u.searchsorted(k,'left') + u.searchsorted(k,'right')) / (2*len(u))
    # The first excluded tie group is excluded in its entirety.
    cut = u[-1-len(u)//10]
    return float(wins.mean()), float((wins*hit).mean()), float(((k>cut)*hit).mean())


def evaluate(z,tau,held,*,held_rx=False,mixed=False):
    if (z.shape[:2] != (15,6) and (held_rx or z.shape[:2] != (12,6))) or not np.isfinite(tau):
        raise ValueError("Expected six validation devices and frozen threshold")
    pairs = [tuple(held)] if held else list(combinations(range(6),2))
    if any(len(set(p)) != 2 or min(p)<0 or max(p)>5 for p in pairs):
        raise ValueError("Incorrect pair")
    tx = np.arange(6)
    by_pair = []
    capture_competitors = bool(held) and held_rx
    if capture_competitors:
        counts = np.zeros((2,6),dtype=np.int64)
        per_probe = np.zeros((3,2,z.shape[2]-5),dtype=np.uint8)
        probes = 0
    domain = np.zeros((len(z),6,4))
    for d,e,s in paired_scores(z,held_rx=held_rx,mixed=mixed):
        true = s[tx,:,tx]
        other = np.where(np.eye(6,dtype=bool)[:,None,:],-np.inf,s).max(-1)
        unique = (true>=tau) & (other<tau)
        gap = true-other
        domain[e] += np.stack((unique.mean(1),(true>=tau).mean(1),(other<tau).mean(1),
                               (gap>0).mean(1)),axis=-1) / (8 if len(z)==15 else 6)
        for i,p in enumerate(pairs):
            if len(by_pair) <= i:
                by_pair.append([])
            u = np.array(p)
            a = np.delete(tx,u)
            m = s[:,:,a]
            best = m.max(-1)
            # Identity ties share credit, including the all-collapsed case.
            credit = (s[a,:,a] == best[a]) / (m[a]==best[a,:,None]).sum(-1)
            auc, oscr, c10 = ranking(best[a],best[u],credit)
            rival = s[u,:,u[::-1]]
            du = true[u]-rival
            pair_id = ((du>0)+.5*(du==0)).mean()
            first = gap[u]>0
            rival_fail = du<=0
            known_fail = (du>0)&(~first)
            if capture_competitors:
                # Identity of the strongest known competitor, conditioned on having
                # beaten the other unseen TX. An exact tie selects the smaller index.
                who = a[m[u].argmax(-1)]
                for j in range(2):
                    counts[j] += np.bincount(who[j][known_fail[j]],minlength=6)
                probes += true.shape[1]
                per_probe[e-12] += unique[u]
            below = first&(true[u]<tau)
            overlap = first&(other[u]>=tau)
            by_pair[i].append([unique[u].mean(), (true[u]>=tau).mean(), (other[u]<tau).mean(),
                               pair_id, np.quantile(gap[u],.1), auc, oscr, c10, credit.mean(),
                               (best[a]>=tau).mean(), (best[u]<tau).mean(),
                               (credit*(best[a]>=tau)).mean(), (credit*(best[a]<tau)).mean(),
                               rival_fail.mean(),known_fail.mean(),below.mean(),overlap.mean()])
    keys = 'S own95 reject5 pair_id gap10 auc oscr ccr10 closed4 C R A loss rival_fail known_fail below overlap'.split()
    result = np.mean(by_pair,axis=1)
    score = dict(zip(keys,result.mean(0).tolist()))
    if capture_competitors:
        # A physical RX8 probe is compared to 4 other RX x 2 other days.
        score.update(S_any=float((per_probe>0).mean()),S_majority=float((per_probe>=5).mean()),
                     S_all=float((per_probe==8).mean()),
                     S_hist=np.bincount(per_probe.ravel(),minlength=9).tolist())
        score['known_competitors']={str(i):dict(probes=probes,counts=row.tolist())
                                    for i,row in zip(held,counts)}
    idx = list(held) if held else list(range(6))
    if held_rx:
        domain = domain[12:]
    rx = domain[:,idx,0].reshape(-1,3,len(idx)).mean((1,2))
    tx_s = domain[:,idx,0].mean(0)
    v = unit(z[12 if held_rx else 0:,idx].reshape(-1,z.shape[-1]).astype(float))
    v -= v.mean(0)
    cov = v.T @ v / len(v)
    trace = float(np.trace(cov))
    return dict(**score, threshold=tau, n_per_domain=int(z.shape[2]), domains=len(by_pair[0]),
                top1_all=float(domain[:,idx,3].mean()), S_by_rx=rx.tolist(), S_by_day=domain[:,idx,0].reshape(-1,3,len(idx)).mean((0,2)).tolist(),
                S_by_tx={str(i):float(x) for i,x in zip(idx,tx_s)}, S_floor=float(min(tx_s)),
                by_pair={'-'.join(map(str,p)):dict(zip(keys,r.tolist())) for p,r in zip(pairs,result)},
                scatter=trace, effective_rank=trace**2/max(float((cov*cov).sum()),1e-20))
