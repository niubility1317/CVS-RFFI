"""R30. Constrain harmful reversals and new admission on the same held supports."""
from dataclasses import dataclass
import numpy as np
from . import scalr_wave as wave
from . import scalr_cohort as held
from .scalr_transfer import physical_folds

loc = wave.loc
votes = wave.pressure.votes
NAMES = ('agree_only','evidence_only','fixed_joint','frontier')


def signals(previous,now,prior_signal,signal):
    """The reference is the frozen uncorrected reading at the previous stage."""
    k = previous.shape[1]
    i = np.arange(len(now))
    p = previous.argmax(1)
    a = now[:,:k].argmax(1)
    conf = np.tanh(loc._margin(previous)/(.2 if k==6 else 1.))
    conf *= np.exp(prior_signal[i,p]-prior_signal.max(1))
    s = now.copy()
    s[i,p] += conf*np.maximum(0.,np.tanh(signal[i,p]-signal[i,a]))
    a = s[:,:k].argmax(1)
    b = s[:,k:].argmax(1)+k
    cue = np.tanh(signal[i,a]-signal[i,b])
    protection = (p==a)*(.25+.75*conf)*(1+np.minimum(cue,0.))
    return s,a,b,cue,protection


def choose(previous,now,prior_signal,signal,y,ref):
    """Search only the bounded affine breakpoints of held decisions."""
    s,a,b,cue,u = signals(previous,now,prior_signal,signal)
    i = np.arange(len(y))
    k = previous.shape[1]
    gap = s[i,a]-s[i,b]
    past = previous.argmax(1)==y
    groups = [past&(y<6),past&(y>=6),y>=k]
    targets = np.array([.95*groups[0].sum(),.90*groups[1].sum(),
                        (ref[groups[2]]==y[groups[2]]).sum()-.005*groups[2].sum()])
    best = None
    for alpha in (0.,.5,1.):
        raw = gap+alpha*cue
        thresholds = -raw[u>0]/u[u>0]
        edges = np.unique(np.r_[0.,thresholds[(thresholds>0)&(thresholds<1)],1.])
        for beta in np.r_[0.,(edges[1:]+edges[:-1])*.5]:
            win = np.where(raw+beta*u>=0,a,b)==y
            counts = np.array([win[g].sum() for g in groups])
            short = np.maximum(0.,targets-counts).sum()
            # One missed opportunity has unit cost. The regularizer breaks close ties.
            balanced = .5*(win[y<6].mean()+win[y>=6].mean())
            key = (short,-balanced+(.5*(alpha-.5)**2+(beta-.5)**2)/len(y))
            if best is None or key<best[0]:
                best = key,float(alpha),float(beta),counts
    return best[1],best[2],best[0][0],best[3],targets


@dataclass
class Frontier:
    stage: str
    alpha: float
    beta: float
    deficit: float
    counts: np.ndarray
    targets: np.ndarray

    @classmethod
    def fit(cls,chain,bank):
        h = chain[-1]
        if bank.stage!=h.version or len(chain)<2:
            raise ValueError('Wrong waveform or registration stage')
        x = np.stack((bank.support.real,bank.support.imag),axis=1)
        y,ids = h.y,np.asarray(h.ids)
        n,k = len(h.names),len(chain[-2].names)
        prior = np.empty((len(y),k))
        out = np.empty((len(y),n))
        paux,aux,ref = np.empty_like(prior),np.empty_like(out),np.empty(len(y),int)
        for tr,te in physical_folds(y,ids):
            models,readers,waves = [],[],[]
            start = 0
            for step in chain:
                stop = len(step.names)
                ix = tr[(y[tr]>=start)&(y[tr]<stop)]
                state = held.inner_step(held.subset(h.features,ix),y[ix],ids[ix],h.fixed,models)
                models.append(state)
                readers.append(votes.Committee.fit(state) if start else None)
                waves.append(wave.Wave.append(state,x[ix],waves[-1] if start else None))
                start = stop
            q = held.subset(h.features,te)
            ref[te] = models[-1].anchor.evaluate(q,q['z_id'],q['teacher_probs'])['parallel'].argmax(1)
            # A four-shot proxy omits pressure, whose own fit needs five observations.
            for end,vectors,scores in [(len(models)-1,paux,prior),(len(models),aux,out)]:
                vectors[te] = waves[end-1].evaluate(x[te])[2]
                base = votes.infer(models[:end],readers[:end],q)[0]['resample']
                scores[te] = wave.fuse(base,vectors[te],True) if end>1 else base
        return cls(h.version,*choose(prior,out,paux,aux,y,ref))

    def save(self,file):
        with open(file,'xb') as stream:
            np.savez(stream,**vars(self))

    @classmethod
    def load(cls,file,h):
        with np.load(file,allow_pickle=False) as a:
            if a['stage'].item()!=h.version:
                raise ValueError('Wrong frontier state')
            return cls(h.version,float(a['alpha']),float(a['beta']),float(a['deficit']),
                       a['counts'],a['targets'])


def infer(chain,policies,f):
    states = [p[0] for p in policies]
    if len(states)!=len(chain):
        raise ValueError('Unmatched history')
    now,dist,raw,z = wave.infer(chain,states,f)
    if len(chain)==1:
        return {key:now['wave'] for key in NAMES},dist,raw,z
    rule = policies[-1][1]
    if rule.stage!=chain[-1].version:
        raise ValueError('Mismatched registration version')
    prev = wave.infer(chain[:-1],states[:-1],f)[0]['wave']
    prior_signal = states[-2][0].evaluate(f['observed_iq'])[2]
    signal = states[-1][0].evaluate(f['observed_iq'])[2]
    s,_,_,cue,u = signals(prev,now['wave'],prior_signal,signal)
    def shift(alpha,beta):
        out = s.copy()
        out[:,:prev.shape[1]] += (alpha*cue+beta*u)[:,None]
        return out
    values = dict(agree_only=shift(0.,.5),evidence_only=shift(.5,0.),
                  fixed_joint=shift(.5,.5),frontier=shift(rule.alpha,rule.beta))
    return values,dist,raw,z


def predict_one(chain,policies,mapped):
    if len(mapped['teacher_probs'])!=1 or len(mapped['observed_iq'])!=1:
        raise ValueError('Single record required')
    out,distance,raw,z = infer(chain,policies,mapped)
    h = chain[-1]
    score = out['frontier']
    return dict(classes=h.names,path=h.path,coordinate_version=h.version,scores=score[0],
                raw_scores=raw[0],local_distances=np.array([distance[0,h.y==i].min() for i in range(len(h.names))]),
                group_gap=float(loc._gap(score)[0]) if len(h.names)>6 else None,
                margin=float(loc._margin(score)[0]),cohort_stability=None if z is None else float(z[0]))
