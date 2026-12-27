"""Estimate each registered template's share of pseudo-unknown competition."""
from functools import cached_property
import numpy as np
from scipy.special import expit, logsumexp

from . import admission, registration_wccn as w, transition, window
from .spectral import DEPTH, SPACE, extract
from .portable import Membership as BaseMembership

VERSION = 'osr-template-exposure-1'
ARMS = ('quartet','peak_event','center','center_event',
        'share','share_event','weighted','weighted_event')
PRIMARY = 'weighted_event'


def shifts(held, omit=None, remove=False):
    """Two background measures, equal weight per TX and high-score weighted.

    Each fold contains a probe row and template column for every device.
    omit drops all its probes. remove also drops its column for pseudo-unknowns.
    """
    n = held.shape[1]
    if held.ndim!=3 or held.shape[2]!=n or n<3:
        raise ValueError('Need square enrollment folds')
    allowed = ~np.eye(n,dtype=bool)
    if omit is not None:
        allowed[omit,:] = False
        if remove:
            allowed[:,omit] = False
    use = allowed.any(1)
    z = np.where(allowed[None,use,:],held[:,use,:],-np.inf)
    logz = logsumexp(z,axis=2,keepdims=True)
    weights = np.exp(z-logz)
    strength = expit(logz-np.log(allowed[use].sum(1))[None,:,None])
    # A TX enters only once, irrespective of its number of held packets.
    total = np.stack((weights,weights*strength)).mean(1).sum(1)
    size = allowed.sum(0)
    valid = size>0
    mass = total[:,valid]*(valid.sum()-1)/size[valid]
    relative = (mass+.5)/(mass.mean(1,keepdims=True)+.5)
    out = np.zeros((2,n))
    out[:,valid] = -np.log(relative)
    return out


def advance(h, past, split, cut):
    global_margin = transition.pool(h)-cut[1,0]
    if split==0:
        return global_margin,global_margin
    present = np.isfinite(h[:,split:]).any(1)
    update = np.full(len(h),-np.inf)
    if present.any():
        tests,win,_ = admission.values(h[present],h[present],split)
        update[present] = win if cut[2,5] else np.minimum(win,tests[:,1]-cut[2,1])
    return global_margin,np.minimum(global_margin,np.maximum(past,update))


def offsets(held, probes, omit=None, remove=False):
    return shifts(held,omit,remove)


def calibration(held, counts, cuts, correct=offsets):
    """Fit a new boundary after removing each probe from bias estimation.

    For the opening budget, delete the focal TX on both axes, recompute the
    normalization on every affected prefix, and retain all past cut values.
    """
    k,n,_ = held.shape
    start = counts[-1] if counts else 0
    positive = []
    negative = []
    past = []
    for fold in range(k):
        panel = held[fold]
        for i in range(n):
            positive.append(panel[i]+correct(panel[None],panel[i],i))
            if i>=start:
                continue
            prev = None
            split = 0
            for j,m in enumerate(counts+[n]):
                z = panel[i,:m]+correct(panel[None,:m,:m],panel[i,:m],i if i<m else None,True)
                if i<m:
                    z[:,i] = -np.inf
                if m==n:
                    negative.append(z)
                    past.append(prev)
                    break
                prev = np.stack([advance(z[b:b+1],None if prev is None else prev[b:b+1],
                                         split,cuts[j,b+2])[1][0] for b in range(2)])
                split=m
    result = np.zeros((2,3,11))
    audit = np.zeros((2,8),int)
    for b in (0,1):
        p = np.asarray(positive)[:,b]
        rule = result[b]
        margin = transition.pool(p)
        rule[:2,0] = np.quantile(margin,.05)
        if not counts:
            continue
        h = np.asarray(negative)[:,b]
        test,win,_ = admission.values(h,h,start)
        eligible = (np.asarray(past)[:,b]<0)&(transition.pool(h)>=rule[1,0])&(win>=0)
        limit = len(h)//50
        cut,free = transition.event_cut(test[:,1],eligible,limit)
        rule[2,1],rule[2,5] = cut,free
        opened = eligible & (free | (test[:,1]>=cut))
        if opened.sum()>limit:
            raise ValueError('Admission risk exceeded on deleted rows')
        # The last four fields are reserved for positive audit counts.
        labels = np.arange(k*n)%n
        new = labels>=start
        prev = None
        for j,m in enumerate(counts):
            shift = correct(held[:,:m,:m],held.reshape(-1,n)[new,:m])[b]
            _,prev = advance(held.reshape(-1,n)[new,:m]+shift,prev,counts[j-1] if j else 0,cuts[j,b+2])
        tests,win,who = admission.values(p[new],p[new],start)
        possible = (prev<0)&(margin[new]>=rule[1,0])&(win>=0)&(who==labels[new])
        audit[b] = (len(h),eligible.sum(),limit,opened.sum(),new.sum(),possible.sum(),
                    new.sum()//50,0 if free else (possible&(tests[:,1]<cut)).sum())
    return result,audit


class Exposure(window.Windows):
    depth,width,version = DEPTH,139,VERSION

    correct = staticmethod(offsets)

    @staticmethod
    def store(held,params):
        params[f'shift_{held.shape[1]}']=shifts(held)

    def offset(self,probes,m,b):
        return self.params[f'shift_{m}'][b]

    @classmethod
    def register(cls,batch,previous=None,params=None):
        if batch.ndim!=4 or batch.shape[1:]!=(5,DEPTH,320) or not len(batch):
            raise ValueError('Expected a five-shot WiSig batch')
        if previous is None:
            if len(batch)!=6 or params is None or params['table'].shape!=(4,139):
                raise ValueError('Wrong frozen comparison parameters or reference panel')
            x,counts,cuts,audit=batch.copy(),[],np.empty((0,4,3,11)),[]
        else:
            if not isinstance(previous,cls) or params is not None:
                raise ValueError('Cannot change enrollment model')
            x,counts,cuts,audit,params=np.concatenate((previous.x,batch)),previous.counts,previous.cuts,list(previous.audit),previous.params
        params = dict(params)
        held = np.stack([w.Comparison(np.delete(x,i,1),params['table'])(x[:,i]) for i in range(5)],axis=1)
        if not np.isfinite(held).all():
            raise ValueError('Unusable support scores')
        this=np.zeros((4,3,11))
        diag=np.zeros((4,8),int)
        for j in range(2):
            h=held[j].reshape(-1,len(x))
            this[j,:2,0]=np.quantile(transition.pool(h),.05)
            this[j,2],check=admission.fit_entry(h,h,counts,cuts[:,j],this[j,1,0])
            diag[j]=check[1]
        this[2:],diag[2:]=calibration(held[1],counts,cuts,cls.correct)
        cls.store(held[1],params)
        return cls(x,counts+[len(x)],np.concatenate((cuts,this[None])),np.stack(audit+[diag]),params)

    @classmethod
    def load(cls,path):
        state = super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for m in state.counts:
                z=f[f'shift_{m}']
                if z.shape!=(2,m) or not np.isfinite(z).all():
                    raise ValueError('Missing historical exposure correction')
                state.params[f'shift_{m}']=z
        return state

    @cached_property
    def comparison(self):
        return w.Comparison(self.x,self.params['table'])

    def margins(self, quartet, center):
        cols=[]
        proof=[quartet,center]
        for j,h in enumerate(proof):
            cols.extend((transition.pool(h)-self.cuts[-1,j,1,0],
                         admission.history(h,h,self.counts,self.cuts[:,j])[:,1]))
        for b in (0,1):
            prev=None
            for j,m in enumerate(self.counts):
                h=center[:,:m]+self.offset(center[:,:m],m,b)
                global_margin,prev=advance(h,prev,self.counts[j-1] if j else 0,self.cuts[j,b+2])
            cols.extend((global_margin,prev))
            proof.append(h)
        return np.column_stack(cols),np.column_stack(proof)

    def scores(self,q):
        return self.margins(*self.comparison(q))


class Membership(BaseMembership):
    space,version,depth,arms,primary,backend=SPACE,VERSION,DEPTH,ARMS,PRIMARY,Exposure

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]


def cached_evidence(root,cfg,state,ids):
    n=len(state.names)
    with np.load(root.parent/cfg['axis_ref']/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
        if (str(f['space'])!=SPACE or f['names'].tolist()!=list(state.names)
                or str(f['split'])!=cfg['splits'][len(state.gate.counts)-1]
                or not np.array_equal(ids,f['ids']) or f['arms'].tolist()[::2]!=['quartet','combined','center','reliable']):
            raise ValueError('Wrong frozen probe order or role')
        h=f['evidence'].reshape(len(ids),4,n)
        return state.gate.margins(h[:,0],h[:,2])
