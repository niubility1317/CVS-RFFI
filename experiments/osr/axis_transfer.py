"""WiSig reference-device estimation of transferable feature reliability."""
from functools import cached_property
import numpy as np

from . import relative, window
from .portable import Membership as BaseMembership
from .response import optimize_pair
from .spectral import DEPTH, SPACE, extract


VERSION = 'osr-wisig-axis-1'
ARMS = ('quartet', 'peak_event', 'combined', 'combined_event',
        'center', 'center_event', 'reliable', 'reliable_event')
PRIMARY = 'reliable_event'
NATIVE = np.r_[8:16, 29:37]
ORDER = np.arange(relative.PANEL)


def estimate(panel):
    """Estimate on reference devices alone, never on incoming probes."""
    if panel.ndim!=4 or panel.shape[0]<4 or panel.shape[1] not in (4,5):
        raise ValueError('Expected at least four disjoint reference devices')
    means = panel.mean(1)
    mu = means.mean(0)
    within = panel.var(1, ddof=1).mean(0)
    signal = np.maximum(0.,means.var(0, ddof=1)-within/panel.shape[1])
    active = np.count_nonzero(within+signal, axis=1, keepdims=True)
    level = (within+signal).sum(1, keepdims=True)/np.maximum(1, active)
    reg = np.maximum(level,1e-12)
    weight = (signal+reg)/(signal+within+2*reg)
    return mu, weight


def similarity(q, centers, reference):
    """Two sets of normalized mean-template cosines, feature blocks kept separate."""
    mu, reliability = estimate(reference)
    a, b = q-mu, centers-mu
    def apply(w):
        aa = np.sum(a*a*w, axis=-1)
        bb = np.sum(b*b*w, axis=-1)
        prod = np.einsum('nvd,cvd->ncv',a*w,b,optimize=True)
        sim = prod/np.sqrt(np.maximum(aa[:,None]*bb[None],1e-24))
        paths = sim.reshape(len(q),len(centers),2,8)
        return np.concatenate((paths[..., :5],paths[..., 5:].mean(-1,keepdims=True)),
                              axis=-1).reshape(len(q),len(centers),12)
    return np.concatenate((apply(1.),apply(reliability)),axis=-1)


def features(q,bank):
    raw = q[:, NATIVE].astype(float)
    support = bank[:, :, NATIVE].astype(float)
    centers = support.mean(1)
    out = np.empty((len(q),len(bank),24))
    for j in ORDER:
        out[:,j:j+1] = similarity(raw,centers[j:j+1],support[ORDER[ORDER!=j]])
    if len(bank)>len(ORDER):
        out[:,len(ORDER):] = similarity(raw,centers[len(ORDER):],support[ORDER])
    return out


def trial(q, bank, y):
    # Same four devices for both candidates. Neither candidate enters the metric.
    raw, support = q[:,NATIVE].astype(float), bank[:,:,NATIVE].astype(float)
    centers = support.mean(1)
    rows = []
    for i in ORDER:
        left = raw[y==i]
        for j in ORDER:
            if i!=j:
                ref = support[(ORDER!=i)&(ORDER!=j)]
                rows.append(similarity(left,centers[[i,j]],ref))
    return np.concatenate(rows)


def source_fit(x,rx,day,y,table):
    if table.shape!=(4,139) or x.shape!=(1728,DEPTH,320):
        raise ValueError('Expected r35 table and spectral prefix')
    ref = relative.source_design(x,rx,day,y,table[0])
    extra = []
    for r in np.unique(rx):
        for d in np.unique(day):
            index = np.stack([np.flatnonzero((rx==r)&(day==d)&(y==c)) for c in ORDER])
            q = (rx==r)&(day!=d)
            for k in (0,5):
                extra.append(trial(x[q],x[index[:,k:k+5]],y[q]))
    z = np.concatenate((ref, np.concatenate(extra)), axis=-1)
    labels = np.broadcast_to(np.array([True, False]), z.shape[:2])
    weights = np.full(z.shape[:2], .5/len(z))
    result = np.zeros_like(table)
    result[:2] = table[[0,3]]
    info = {}
    for k in (0,1):
        width = relative.WIDTH
        ix = np.r_[:width, width+12*k:width+12*(k+1)]
        w, info[ARMS[4+2*k]] = optimize_pair(z,ix,labels,weights)
        result[k+2,:width+12], result[k+2,-1] = w[ix], w[-1]
    return dict(table=result),info


class AxisTransfer(window.Windows):
    depth, width, version = DEPTH, 139, VERSION

    @staticmethod
    def predict(q,bank,params):
        w = params['table']
        h, probes, means = relative.observe(q,bank,w[0])
        return AxisTransfer.combine(q, bank, w, h, probes, means)

    @cached_property
    def reference_means(self):
        # Only registration features contribute. A new registration builds a new gate.
        x = self.x.reshape(-1, DEPTH, 320)
        _, ref = relative.responses(x, self.x[:relative.PANEL], self.params['table'][0])
        return ref.reshape(*self.x.shape[:2], relative.PANEL, -1).mean(1)

    def scores(self, q):
        w = self.params['table']
        h, probes = relative.responses(q, self.x, w[0])
        return self.apply_scores(self.combine(q, self.x, w, h, probes, self.reference_means))

    @staticmethod
    def combine(q, bank, w, h, probes, means):
        ref = relative.match_features(h,probes,means)
        out = [h,ref@w[1,:relative.WIDTH]+w[1,-1]]
        extra = features(q,bank)
        for k in (0,1):
            z = np.concatenate((ref, extra[:,:,12*k:12*(k+1)]),axis=-1)
            out.append(z@w[k+2,:z.shape[-1]]+w[k+2,-1])
        if not np.isfinite(out).all():
            raise ValueError('Nonfinite centered evidence')
        return np.stack(out)


class Membership(BaseMembership):
    space,version,depth,arms,primary,backend = SPACE,VERSION,DEPTH,ARMS,PRIMARY,AxisTransfer

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
