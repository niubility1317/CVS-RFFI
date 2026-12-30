"""Keep a five-record original roster and let later devices register ten records."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .scalr_background import compete
from .scalr_corroboration import products, preserve, rerank
from .scalr_originals import Originals, refine_originals
from .scalr_paired_metric import views
from .scalr_prefix_evidence import review_cases, restore
from .scalr_runtime import Prepared
from .scalr_shared_budget import SESSIONS, SharedBudget, Gallery, subset
from .scalr_spectral_domain import kernel, unit, refine
from .scalr_subband import normalize, windows


ARMS=('base','base_direct','raw','pagr','new_blocks','donor_only','fixed_donor',
      'old_more','old_direct','both_more','both_direct','pooled','pooled_direct',
      'raw_full','new_direct','new_more')


def peak(z, counts):
    """Each five-packet maximum gets equal weight within its device."""
    if z.shape[-1] != sum(counts):
        raise ValueError('Mismatched physical columns')
    blocks = counts//5
    v = z.reshape(*z.shape[:-1], -1, 5).max(-1)
    return np.add.reduceat(v, np.cumsum(blocks)-blocks, axis=-1)/blocks


def background(z, y, counts, aggregate=peak):
    top = aggregate(z, counts)
    others = y[:, None] != np.arange(len(counts))
    mu = (top*others).sum(-1)/(len(counts)-1)
    sd = np.sqrt((((top-mu[..., None])**2)*others).sum(-1)/(len(counts)-1))
    return mu, sd.clip(1.e-8)


def weights(z, y, counts):
    """Give each ordered device pair identical mass, omitting self comparisons."""
    n = len(y)
    same = y[:,None] == y[None,:]
    size = counts[y].astype(float)
    within = (same & ~np.eye(n, dtype=bool))/(size*(size-1))[:,None]
    between = (~same)/(size[:,None]*size[None,:])
    def stats(w):
        w = w/w.sum()
        mu = np.einsum('bij,ij->b', z, w)
        return mu, np.einsum('bij,ij->b', (z-mu[:,None,None])**2, w)
    a, va = stats(within)
    b, vb = stats(between)
    gain = (a-b).clip(1.e-7)/(va+vb+1.e-8)
    return gain/gain.sum()


def first_blocks(counts):
    return (np.cumsum(counts)[:, None]-counts[:, None]+np.arange(5)).ravel()


@dataclass(frozen=True)
class MixedGallery:
    aggregate = staticmethod(peak)
    support: tuple
    counts: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    transform: np.ndarray
    weight: np.ndarray
    projected: np.ndarray
    location: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, support, counts, *, all_centers=True, all_donors=True):
        counts = np.asarray(counts, dtype=int)
        n = len(counts)
        if (n<6 or not np.isin(counts,[5,10]).all() or
                any(len(a) != counts.sum() for a in support)):
            raise ValueError('Expect five or ten distinct records per device')
        def select(all_records):
            if all_records:
                return support, counts
            ix = first_blocks(counts)
            return tuple(a[ix] for a in support), np.full(n, 5)
        centers, kc = select(all_centers)
        donors, kd = select(all_donors)
        yc, yd = (np.repeat(np.arange(n), k) for k in (kc,kd))
        mu, sd = background(np.stack(products(donors, centers)), yc, kd, cls.aggregate)
        w = next(windows(donors[0]))
        # Sum the within-device second moments with weight 1 / number of devices.
        cov = w.conj().swapaxes(1,2)@(w/kd[yd][None,:,None])/n
        eigen, u = np.linalg.eigh(cov)
        transform = u/np.sqrt(np.maximum(eigen+.1*eigen.mean(1,keepdims=True),1.e-12))[:,None,:]
        z = unit(w@transform)
        weight = weights(kernel(z,z),yd,kd)
        bank = z if all_centers==all_donors else unit(next(windows(centers[0]))@transform)
        loc, scale = background(np.einsum('b,bij->ij',weight,kernel(bank,z)),yc,kd,cls.aggregate)
        return cls(centers,kc,mu,sd,transform,weight,bank,loc,scale)

    def predict(self, packet, source, cut, vote):
        record = np.stack(products(self.support, packet))
        local, joint, native = self.aggregate(record, self.counts)
        _, paired, original = self.aggregate((record-self.mean[:,None,:])/self.sd[:,None,:], self.counts)
        w = unit(next(windows(packet[0]))@self.transform)
        response = np.einsum('b,bij->ij',self.weight,kernel(w,self.projected))
        shape = self.aggregate(response,self.counts)
        white = self.aggregate((response-self.location)/self.scale,self.counts)
        result = {}
        for direct, match, z in ((False,joint,paired),(True,native,original)):
            s = source['direct' if direct else 'paired']
            free = rerank(s,local,match,scale=.5)
            protected = preserve(s,free,cut)
            adjusted = refine(compete(protected,free,white,z,cut),shape)
            cases = review_cases(adjusted,local,white,z,cut)
            initial = vote(1,cases[2],direct)
            past = vote(-1,cases[3] & (cases[4]<.5),direct)
            revised = restore(adjusted,cases,initial,past)
            result['pooled_direct' if direct else 'pooled'] = refine_originals(revised,local,match)
        return result


def inputs_for(results):
    """All component scores refer to one receiver, prefix and group of current packets."""
    def mean(index,key):
        return np.mean([v[index][key] for v in results],axis=0)
    source = dict(paired=mean(2,'memory'), direct=mean(2,'mem_direct'),
                  raw=mean(0,-1), pagr=mean(1,-1))
    def vote(length,mask,direct):
        if not mask.any():
            return np.full(len(mask),-1,int)
        pos = 0 if length==1 else -2
        scores = mean(0,pos)
        if not direct:
            scores = normalize(scores)+normalize(mean(1,pos))
        return scores.argmax(1)
    return source, vote


def merged(first, second, counts):
    """Merge distinct slots at the same name only. Do not replicate the smaller group."""
    if (first.names!=second.names or first.sid!=second.sid or first.k!=5 or second.k!=5
            or len(first.names)!=len(counts) or not np.isin(counts,[5,10]).all()):
        raise ValueError('Mismatched five-record components')
    def join(a,b):
        return np.concatenate([np.concatenate((a[j*5:j*5+5],b[j*5:j*5+5]))[:n]
                               for j,n in enumerate(counts)])
    a,b = np.array(first.ids),np.array(second.ids)
    if not np.array_equal((a==b).reshape(-1,5), np.repeat((counts==5)[:,None],5,1)):
        raise ValueError('Reused physical support in a doubled group')
    ids = tuple(join(a,b))
    if len(set(ids))!=sum(counts):
        raise ValueError('Repeated physical enrollment')
    return ids,tuple(join(*v) for v in zip(first.combined.support,second.combined.support,strict=True))


def extend_block(previous, names, inputs, ids, rule, sid, block):
    start = len(previous.names) if previous else 0
    k = len(ids)//len(names)
    if (k not in (5,10) or len(ids)!=k*len(names) or block not in range(k//5)
            or any(len(x)!=len(ids) for f in inputs for x in f.values())):
        raise ValueError('Invalid arrival payload')
    idx = (np.arange(len(names))[:,None]*k + np.arange(5)+block*5).ravel()
    y = np.repeat(np.arange(start,start+len(names)),5)
    return SharedBudget.extend(previous,5,names,tuple(subset(f,idx) for f in inputs),
                               y,np.asarray(ids)[idx],rule,sid)


def prepare(state):
    return Prepared.prepare(Originals.fit(state.members[0]),cached=True)


@dataclass(frozen=True)
class Arrivals:
    """Deployable state. The six original names have exactly 30 physical records."""
    first: SharedBudget
    second: SharedBudget
    ids: tuple
    gallery: MixedGallery
    models: tuple

    @classmethod
    def extend(cls, previous, names, inputs, labels, ids, rule, sid):
        start = 0 if previous is None else len(previous.first.names)
        k = 5 if not start else 10
        if (len(ids)!=k*len(names) or not np.array_equal(labels,np.repeat(np.arange(start,start+len(names)), k))
                or len(set(ids))!=len(ids) or (previous and set(ids).intersection(previous.ids))):
            raise ValueError('Only five original and ten arrival observations per identity')
        a = extend_block(previous.first if previous else None,names,inputs,ids,rule,sid,0)
        b = extend_block(previous.second,names,inputs,ids,rule,sid,1) if previous else a
        counts = np.where(np.arange(len(a.names))<6,5,10)
        enrolled,bank = merged(a,b,counts)
        return cls(a,b,enrolled,MixedGallery.fit(bank,counts),tuple(prepare(m) for m in
                                                                   ((a,b) if previous else (a,))))

    @property
    def cut(self):
        return len(self.first.previous.names) if self.first.previous else 0

    def evaluate(self, a, b):
        packet = views(a,b)
        results = tuple(model.prefix_batch(a,b) for model in self.models)
        source,vote = inputs_for(results)
        out = self.gallery.predict(packet,source,self.cut,vote)
        return dict(new_more=out['pooled'],new_direct=out['pooled_direct'],raw=source['raw'],
                    pagr=source['pagr']),results,packet

    def predict_one(self, a, b):
        if len(a['observed_iq'])!=1 or len(b['observed_iq'])!=1:
            raise ValueError('Expected exactly one packet')
        out = self.evaluate(a,b)[0]
        res = self.first.packet_result(dict(out,pooled=out['new_more'],pooled_direct=out['new_direct']))
        res['coordinate_version'] = 'aligned/arrivals/'+self.first.sid+'/O5N10'
        return res

    def save_delta(self, path, a, b):
        start = 0 if not self.cut else 30+(self.cut-6)*10
        ids = self.ids[start:]
        if (not np.array_equal(a['observed_iq'],b['observed_iq']) or
                any(len(x)!=len(ids) for f in (a,b) for x in f.values())):
            raise ValueError('Wrong new support payload')
        with Path(path).open('xb') as stream:
            np.savez_compressed(stream, ids=ids,names=self.first.names,sid=self.first.sid,
                                rule=json.dumps(self.first.rule),**{'a_'+k:v for k,v in a.items()},
                                **{'b_'+k:v for k,v in b.items() if k!='observed_iq'})

    @classmethod
    def load(cls, directory, n, split_ids):
        if n not in SESSIONS:
            raise ValueError('Unknown roster')
        state = None
        for i,count in enumerate(SESSIONS):
            with np.load(Path(directory)/f'arrival-{count}.npz',allow_pickle=False) as d:
                names = tuple(d['names'].tolist())
                old = state.first.names if state else ()
                if names[:len(old)]!=old or len(names)!=6+count or str(d['sid'])!=split_ids[i]:
                    raise ValueError('Wrong prefix or registration order')
                a,b = ({k[2:]:d[k] for k in d if k.startswith(tag)} for tag in ('a_','b_'))
                b['observed_iq'] = a['observed_iq']
                y = np.repeat(np.arange(len(old),len(names)),10 if state else 5)
                state = cls.extend(state,names[len(old):],(a,b),y,d['ids'],
                                   json.loads(d['rule'].item()),str(d['sid']))
            if count==n:
                return state


@dataclass(frozen=True)
class Panel:
    """Factorial controls. The extra old packets never enter the deployment state."""
    primary: Arrivals
    extra: tuple
    models: tuple
    old: MixedGallery
    both: MixedGallery
    full: Gallery
    donor: MixedGallery
    fixed: MixedGallery

    @classmethod
    def extend(cls, previous, names, inputs, labels, ids, rule, sid):
        start = 0 if not previous else len(previous.primary.first.names)
        if (len(ids)!=10*len(names) or not np.array_equal(labels,np.repeat(np.arange(start,start+len(names)),10))
                or len(set(ids))!=len(ids)):
            raise ValueError('Expected the current K10 envelope')
        # Split the available records before fitting any model.
        active = np.arange(len(ids)) if previous else np.flatnonzero(np.arange(len(ids))%10<5)
        packet = tuple(subset(f,active) for f in inputs)
        primary = Arrivals.extend(previous.primary if previous else None,names,packet,
                                  labels[active],np.asarray(ids)[active],rule,sid)
        a = primary.first
        c = extend_block(previous.extra[0] if previous else None,names,inputs,ids,rule,sid,0 if previous else 1)
        d = extend_block(previous.extra[1],names,inputs,ids,rule,sid,1) if previous else c
        k = np.where(np.arange(len(a.names))<6,10,5)
        _, old = merged(a,c,k)
        _, both = merged(a,d,np.full(len(k),10))
        all_y = np.repeat(np.arange(len(k)),10)
        mix = primary.gallery
        return (cls(primary,(c,d),tuple(prepare(v) for v in ((c,d) if previous else (c,))),
                    MixedGallery.fit(old,k),MixedGallery.fit(both,np.full(len(k),10)),
                    Gallery.fit(both,all_y,10,False),
                    MixedGallery.fit(mix.support,mix.counts,all_centers=False),
                    MixedGallery.fit(mix.support,mix.counts,all_donors=False)), packet)

    def evaluate(self,a,b):
        main = self.primary
        out, rows, packet = main.evaluate(a,b)
        alt = tuple(m.prefix_batch(a,b) for m in self.models)
        A, B, C, D = rows[0],rows[-1],alt[0],alt[-1]
        def run(bank,parts):
            source,vote = inputs_for(parts)
            return bank.predict(packet,source,main.cut,vote)
        base = run(main.first.combined,(A,))
        second = run(main.second.combined,(B,)) if main.cut else base
        old = run(self.old,(A,C))
        both = run(self.both,(A,D))
        full = run(self.full,(A,D))
        out.update(base=base['pooled'],base_direct=base['pooled_direct'],
                   new_blocks=.5*(base['pooled']+second['pooled']),
                   donor_only=run(self.donor,(A,))['pooled'],
                   fixed_donor=run(self.fixed,rows)['pooled'],
                   old_more=old['pooled'],old_direct=old['pooled_direct'],
                   both_more=both['pooled'],both_direct=both['pooled_direct'],
                   pooled=full['pooled'],pooled_direct=full['pooled_direct'],
                   raw_full=.5*(A[0][-1]+D[0][-1]))
        return out
