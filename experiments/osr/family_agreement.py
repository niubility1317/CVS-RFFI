"""Cross-check neural and frequency signatures on every causal enrollment prefix."""
from functools import cached_property

import numpy as np

from . import admission, axis_transfer, relative, spectral, transition, window
from .portable import Membership as BaseMembership
from .spectral import DEPTH, SPACE, extract

VERSION = 'osr-wisig-family-agreement-1'
ARMS = ('quartet','peak_event','center','center_event',
        'cross_peak','cross_event','overlap','overlap_event')
PRIMARY = 'overlap_event'
NEURAL = np.r_[0:48,51:99]
RADIO = np.r_[48:51,99:138]


def observe(q, bank, table, means):
    z = spectral.measurements(q,bank)[0]
    h = z @ table[0,:138] + table[0,-1]
    probes = np.concatenate((z[:,:6,relative.COLUMNS],h[:,:6,None]),axis=2)
    base = axis_transfer.AxisTransfer.combine(q,bank,table,h,probes,means)[2]
    return np.stack((h,base,z[...,NEURAL]@table[0,NEURAL],z[...,RADIO]@table[0,RADIO]))


def references(bank, table):
    _, panel = relative.responses(bank.reshape(-1,DEPTH,320),bank[:6],table[0])
    return panel.reshape(*bank.shape[:2],6,-1).mean(1)


def adjust(raw):
    """Use only visible columns. A removed identity is -inf in every family."""
    _, joint, left, right = raw
    n = np.isfinite(left).sum(1)
    if not np.all(n):
        raise ValueError('No eligible transmitter')
    i = np.arange(len(n))
    a,b = left.argmax(1),right.argmax(1)
    penalty = .5*((left[i,b]-left[i,a]) + (right[i,a]-right[i,b]))
    # log of N times the posterior overlap, zero for a uniform family.
    norm = np.logaddexp.reduce
    overlap = np.log(n)+norm(left+right,axis=1)-norm(left,axis=1)-norm(right,axis=1)
    return np.stack((joint+penalty[:,None],joint+overlap[:,None]))


def replay(raw, index, counts, cuts):
    for k,n in enumerate(counts):
        z = adjust(raw[:,:,:n])[index]
        global_margin = transition.pool(z)-cuts[k,1,0]
        if not k:
            active = global_margin
        else:
            start = counts[k-1]
            present = np.isfinite(z[:,start:]).any(1)
            new = np.full(len(z),-np.inf)
            if present.any():
                h = z[present]
                tests,win,_ = admission.values(h,h,start)
                cut = cuts[k,2]
                new[present] = win if cut[5] else np.minimum(win,tests[:,1]-cut[1])
            active = np.minimum(global_margin,np.maximum(active,new))
    return global_margin, active, z


def calibrate(raw, mode, counts, past):
    """Re-evaluate both nomination families after removing a virtual unknown."""
    current = np.zeros((3,11))
    diag = np.zeros(8,int)
    h = adjust(raw)[mode]
    current[:2,0] = np.quantile(transition.pool(h),.05)
    if counts:
        n, start = h.shape[1], counts[-1]
        y = np.arange(len(h))%n
        old = y<start
        virtual = raw[:,old].copy()
        virtual[:,np.arange(old.sum()),y[old]] = -np.inf
        neg = adjust(virtual)[mode]
        pos = h[~old]
        def candidates(inputs,z):
            _, earlier, _ = replay(inputs,mode,counts,past)
            tests,win,who = admission.values(z,z,start)
            ok = (earlier<0)&(transition.pool(z)>=current[1,0])&(win>=0)
            return tests[:,1],ok,who
        s,eligible,_ = candidates(virtual,neg)
        v,possible,winner = candidates(raw[:,~old],pos)
        possible &= winner==y[~old]
        budget = int(old.sum()//50)
        cut,free = transition.event_cut(s,eligible,budget)
        current[2,1],current[2,5] = cut,free
        accepted = int(eligible.sum()) if free else int((s[eligible]>=cut).sum())
        if accepted > budget:
            raise RuntimeError('Wrong pseudo-unknown admission budget')
        diag[:] = old.sum(),eligible.sum(),budget,accepted,len(pos),possible.sum(),len(pos)//50,0 if free else (v[possible]<cut).sum()
    return current,diag


class Agreement(window.Windows):
    depth,width,version = DEPTH,139,VERSION

    @classmethod
    def register(cls,batch,previous=None,params=None):
        if batch.ndim!=4 or batch.shape[1:]!=(5,DEPTH,320) or not len(batch):
            raise ValueError('Need five valid observations per device')
        if previous is None:
            if len(batch)!=6 or params is None or params['table'].shape!=(4,139):
                raise ValueError('Need the initial six anchors and r47 table')
            bank,counts,cuts,audit = batch.copy(),[],np.empty((0,4,3,11)),[]
        else:
            if params is not None or not isinstance(previous,cls):
                raise ValueError('Incompatible registration state')
            bank = np.concatenate((previous.x,batch))
            counts,cuts,audit,params = previous.counts,previous.cuts,list(previous.audit),previous.params
        table = params['table']
        parts = []
        for i in range(5):
            keep = np.delete(bank,i,axis=1)
            parts.append(observe(bank[:,i],keep,table,references(keep,table)))
        held = np.concatenate(parts,axis=1)
        if not np.isfinite(held).all():
            raise ValueError('Non-finite support evidence')
        rows,checks = [],[]
        for j in range(2):
            h = held[j]
            row = np.zeros((3,11))
            row[:2,0] = np.quantile(transition.pool(h),.05)
            row[2],diag = admission.fit_entry(h,h,counts,cuts[:,j],row[1,0])
            rows.append(row)
            checks.append(diag[1])
        for mode in range(2):
            row,diag = calibrate(held,mode,counts,cuts[:,mode+2])
            rows.append(row)
            checks.append(diag)
        return cls(bank,counts+[len(bank)],np.concatenate((cuts,np.array(rows)[None])),
                   np.stack(audit+[checks]),params)

    @cached_property
    def means(self):
        return references(self.x,self.params['table'])

    def scores(self,q):
        raw = observe(q,self.x,self.params['table'],self.means)
        scores, evidence = [],[]
        for j in range(2):
            h = raw[j]
            scores.extend((transition.pool(h)-self.cuts[-1,j,1,0],
                           admission.history(h,h,self.counts,self.cuts[:,j])[:,1]))
            evidence.append(h)
        for mode in range(2):
            a,b,h = replay(raw,mode,self.counts,self.cuts[:,mode+2])
            scores.extend((a,b))
            evidence.append(h)
        return np.column_stack(scores),np.column_stack(evidence)


class Membership(BaseMembership):
    space,version,depth,arms,primary,backend = SPACE,VERSION,DEPTH,ARMS,PRIMARY,Agreement

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
