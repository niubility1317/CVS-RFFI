"""One-receiver SCALR. Share only enrolled support evidence across disjoint K5 estimators."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .scalr_background import compete, estimate, standardized
from .scalr_budget import Budget, SESSIONS, groups, subset
from .scalr_continuity import Continuity
from .scalr_corroboration import products, maxima, rerank, preserve
from .scalr_memory import Memory
from .scalr_originals import refine_originals
from .scalr_pagr_fusion import Dual
from .scalr_paired_metric import Transfer, views
from .scalr_pool_steer import Steering
from .scalr_prefix_evidence import review_cases, restore, earlier_scores
from .scalr_spectral_domain import Bands, refine, unit, moments, kernel
from .scalr_stacking import Stacking
from .scalr_subband import normalize, windows
from .scalr_trust import Trust
from ..scalr_registration import Registration


ARMS = ('raw', 'pagr', 'mean', 'block_direct', 'blocks', 'initial', 'pooled_direct', 'pooled')


def single_bands(w, y, keep):
    """One shot. Estimate second moments only and keep the band weights uniform."""
    donor = w[:, keep]
    g = donor.conj().swapaxes(1, 2) @ donor / len(y[keep])
    lam, u = np.linalg.eigh(g)
    transform = u / np.sqrt(np.maximum(lam + .1*lam.mean(1, keepdims=True), 1.e-12))[:, None]
    data = unit(w @ transform)
    weight = np.full(len(data), 1/len(data))
    mu, sd = moments(kernel(data, data).mean(0), y)
    return Bands(transform, weight, data, mu, sd, len(y))


@dataclass(frozen=True)
class Gallery:
    support: tuple
    profiles: tuple
    k: int

    @classmethod
    def fit(cls, support, y, k, controls):
        n = len(y)//k
        if not np.array_equal(y, np.repeat(np.arange(n), k)) or n < 6:
            raise ValueError('Need an equal number of records from each enrolled class')
        ref = products(support, support)
        freq = next(windows(support[0]))
        fit = single_bands if k == 1 else Bands.fit
        masks = [np.ones(n, bool)]
        if controls and n > 6:
            masks.append(np.arange(n) < 6)
        banks = tuple((estimate(ref, y, m), fit(freq, y, m[y])) for m in masks)
        return cls(support, banks, k)

    def predict(self, observed, source, cut, vote, *, matched=None):
        record = products(self.support, observed) if matched is None else matched[0]
        local, joint, native = maxima(record, self.k)
        n = local.shape[1]
        w = next(windows(observed[0])) if matched is None else matched[1]
        out = {}
        for index, (stats, filters) in enumerate(self.profiles):
            peak, white, _ = filters.match(w)
            _, calibrated, raw = standardized(record, n, stats)
            for direct, match, z in ((False, joint, calibrated), (True, native, raw)):
                if direct and index:
                    continue
                s = source['direct' if direct else 'paired']
                free = rerank(s, local, match, scale=.5)
                protected = preserve(s, free, cut)
                adjusted = refine(compete(protected, free, white, z, cut), peak)
                case = review_cases(adjusted, local, white, z, cut)
                first = vote(1, case[2], direct)
                last = vote(-1, case[3] & (case[4] < .5), direct)
                revised = restore(adjusted, case, first, last)
                key = 'initial' if index else 'pooled_direct' if direct else 'pooled'
                out[key] = refine_originals(revised, local, match)
        out.setdefault('initial', out['pooled'])
        return out


def fit_block(previous, names, y, ids, inputs, rule, sid):
    def enroll(bank, path, f):
        version = f'aligned/{path}/{sid}'
        if bank is None:
            return Registration.start(names, f, y, ids, path=path, version=version, fixed=rule,
                                      readout='neighbor')
        return bank.append(names, f, y, ids, version=version)
    raw = enroll(None if previous is None else previous.pair.raw, 'S0Q0', inputs[0])
    recovered = enroll(None if previous is None else previous.pair.restored, 'PGT2_F', inputs[1])
    pair = Dual.fit(raw, recovered, False)
    transfer = Transfer.fit(pair, False)
    return Memory(Stacking.fit(Trust.fit(Continuity.fit(Steering.fit(transfer)))))


@dataclass(frozen=True)
class SharedBudget:
    names: tuple
    ids: tuple
    k: int
    rule: dict
    sid: str
    members: tuple
    combined: Gallery
    individual: tuple
    previous: object

    @classmethod
    def extend(cls, previous, k, names, inputs, y, ids, rule, sid):
        names = tuple(names)
        old = () if previous is None else previous.names
        size = len(old)+len(names)
        prefix = () if previous is None else previous.ids
        fresh = tuple(str(t) for t in ids)
        if (k not in (1, 5, 10, 20) or len(set(old+names)) != size
                or len(fresh) != k*len(names) or len(set(prefix+fresh)) != len(prefix)+len(fresh)
                or not np.array_equal(y, np.repeat(np.arange(len(old), size), k))
                or (previous is None and size != 6)
                or (previous is not None and (previous.k != k or previous.rule != rule
                    or previous.sid == sid or (len(old), size) not in ((6, 8), (8, 11), (11, 16), (16, 26))))
                or len(inputs) != 2 or any(len(x) != len(y) for f in inputs for x in f.values())):
            raise ValueError('Wrong roster, receiver support count, or registration history')
        data = views(*inputs)
        if previous is not None:
            data = tuple(np.concatenate((v, w)) for v, w in zip(previous.combined.support, data, strict=True))
        labels = np.repeat(np.arange(size), k)
        combined = Gallery.fit(data, labels, k, True)
        if k == 1:
            members = tuple(Budget.extend(None if previous is None else previous.members[i],
                                         1, names, f, y, fresh, rule, sid, readout='neighbor')
                            for i, f in enumerate(inputs))
            parts = ()
        else:
            members = tuple(fit_block(None if previous is None else previous.members[i],
                                      names, y[ix], np.asarray(fresh)[ix],
                                      tuple(subset(f, ix) for f in inputs), rule, sid)
                            for i, ix in enumerate(groups(y, k)))
            parts = tuple(Gallery.fit(tuple(f[ix] for f in data), labels[ix], 5, False)
                          for ix in groups(labels, k)) if k > 5 else ()
        return cls(old+names, prefix+fresh, k, rule, sid, members, combined, parts, previous)

    def evaluate(self, a, b):
        from ..scalr_cross_guarded import parent_scores
        q = views(a, b)
        cut = len(self.previous.names) if self.previous else 0
        if self.k == 1:
            raw = self.members[0].evaluate(a)
            rec = self.members[1].evaluate(b)
            source = dict(raw=raw, pagr=rec, direct=normalize(raw),
                          paired=(normalize(raw)+normalize(rec))*.5)
            models = [source]
        else:
            models = [parent_scores(obj, a, b, with_views=True) for obj in self.members]
            source = {key: np.mean([item[key] for item in models], axis=0) for key in models[0]}

        def voter(members):
            def vote(length, mask, direct):
                result = np.full(len(mask), -1, int)
                if not mask.any():
                    return result
                if self.k == 1:
                    old = self.previous
                    if length == 1:
                        while old.previous:
                            old = old.previous
                    raw = old.members[0].evaluate(subset(a, mask))
                    if not direct:
                        rec = old.members[1].evaluate(subset(b, mask))
                else:
                    raw = np.mean([earlier_scores(m.pair.raw, a, length, mask) for m in members], axis=0)
                    if not direct:
                        rec = np.mean([earlier_scores(m.pair.restored, b, length, mask)
                                       for m in members], axis=0)
                result[mask] = (raw if direct else normalize(raw)+normalize(rec)).argmax(1)
                return result
            return vote

        out = self.combined.predict(q, source, cut, voter(self.members))
        out.update(raw=source['raw'], pagr=source['pagr'], mean=.5*(source['raw']+source['pagr']))
        if self.individual:
            parts = [bank.predict(q, local, cut, voter((m,)))
                     for bank, local, m in zip(self.individual, models, self.members, strict=True)]
            out['blocks'] = np.mean([v['pooled'] for v in parts], axis=0)
            out['block_direct'] = np.mean([v['pooled_direct'] for v in parts], axis=0)
        else:
            out.update(blocks=out['pooled'], block_direct=out['pooled_direct'])
        return out

    def predict_one(self, a, b):
        if len(a['observed_iq']) != 1:
            raise ValueError('Expected one received record')
        return self.packet_result(self.evaluate(a,b))

    def packet_result(self, rows):
        scores = rows['pooled'][0]
        names = self.names
        order = tuple(sorted(range(len(names)), key=lambda i: (-float(scores[i]), names[i])))
        v = np.sort(scores)
        return dict(classes=names, winner=names[order[0]], scores=scores, direct=rows['pooled_direct'][0],
                    raw=rows['raw'][0], restored=rows['pagr'][0], candidate_order=order,
                    coordinate_version=f'aligned/shared/{self.sid}/K{self.k}', rejection_enabled=False,
                    margin=float(v[-1]-v[-2]), group_margin=float(scores[:6].max()-scores[6:].max())
                    if len(names)>6 else None)

    def save_delta(self, path, a, b):
        start = 0 if self.previous is None else len(self.previous.ids)
        ids = self.ids[start:]
        if (any(len(v) != len(ids) for f in (a,b) for v in f.values())
                or not np.array_equal(a['observed_iq'], b['observed_iq'])):
            raise ValueError('Mismatched enrollment payload')
        with Path(path).open('xb') as stream:
            np.savez_compressed(stream, ids=ids, k=self.k, names=self.names, sid=self.sid,
                                rule=json.dumps(self.rule), **{'a_'+key:v for key,v in a.items()},
                                **{'b_'+key:v for key,v in b.items() if key!='observed_iq'})

    @classmethod
    def load(cls, directory, n, split_ids):
        if n not in SESSIONS:
            raise ValueError('Unknown prefix')
        state = None
        for pos, count in enumerate(SESSIONS):
            with np.load(Path(directory)/f'support-{count}.npz', allow_pickle=False) as meta:
                names = tuple(meta['names'].tolist())
                start = len(state.names) if state else 0
                if len(names)!=6+count or (state and names[:start]!=state.names) or str(meta['sid'])!=split_ids[pos]:
                    raise ValueError('Mismatched registration snapshot')
                a = {k[2:]:meta[k] for k in meta if k.startswith('a_')}
                b = {k[2:]:meta[k] for k in meta if k.startswith('b_')}
                b['observed_iq'] = a['observed_iq']
                k = int(meta['k'])
                y = np.repeat(np.arange(start, len(names)), k)
                state = cls.extend(state, k, names[start:], (a, b), y, meta['ids'],
                                   json.loads(meta['rule'].item()), str(meta['sid']))
            if count == n:
                return state


@dataclass(frozen=True)
class PreparedBudget:
    """One physical query, all calibrated support blocks, no diagnostic re-fits."""

    state: SharedBudget
    blocks: tuple
    gallery: Gallery

    @classmethod
    def prepare(cls,state):
        from .scalr_originals import Originals
        from .scalr_runtime import Prepared
        if state.k not in (5,10,20) or len(state.members)*5!=state.k:
            raise ValueError('The cached readout uses disjoint five-shot blocks')
        gallery=Gallery(state.combined.support,state.combined.profiles[:1],state.k)
        blocks=tuple(Prepared.prepare(Originals.fit(m),cached=True) for m in state.members)
        return cls(state,blocks,gallery)

    @property
    def projection_bytes(self):
        return sum(v.projections.nbytes for v in self.blocks)

    def predict_one(self,a,b):
        # Every member supplies the same packet in its own frozen prefix coordinates.
        values=[v.prefix_scores(a,b) for v in self.blocks]
        def mean(which,key):
            return np.mean([v[which][key] for v in values],axis=0)
        source=dict(paired=mean(2,'memory'),direct=mean(2,'mem_direct'),
                    raw=mean(0,-1),pagr=mean(1,-1))
        def vote(length, mask, direct):
            if not mask.any():
                return np.full(len(mask),-1,int)
            index=0 if length==1 else -2
            pre=mean(0,index)
            if not direct:
                pre=normalize(pre)+normalize(mean(1,index))
            return pre.argmax(1)

        # Concatenate contiguous K5 slots *within each name*. Joining entire
        # flattened blocks would assign scores from another identity.
        count=len(self.state.names)
        records=tuple(np.concatenate([v[3][0][i].reshape(1,count,5) for v in values],
                                     axis=2).reshape(1,-1) for i in range(3))
        cut=len(self.state.previous.names) if self.state.previous else 0
        scores=self.gallery.predict(None,source,cut,vote,matched=(records,values[0][3][1]))
        scores.update(raw=source['raw'],pagr=source['pagr'])
        return self.state.packet_result(scores)
