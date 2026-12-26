"""R34. Group-specific empirical risk and admission thresholds on physical support folds."""
from dataclasses import dataclass
import numpy as np

from . import scalr_cohort as held, scalr_prefix as prefix
from .scalr_transfer import physical_folds

wave = prefix.wave
votes = prefix.votes
loc = prefix.loc

NAMES = ('keep_quantile','admit_quantile','pooled_quantile','quantile')


def contrast(previous,now):
    k = previous.shape[1]
    p = previous.argmax(1)
    left,right = now[:,:k],now[:,k:]
    trust = np.tanh(loc._margin(previous))*(.5+.5*(p==left.argmax(1)))
    gap = left.max(1)-right.max(1)+trust
    return p,right.argmax(1)+k,gap


def thresholds(previous,now,y,ref,tolerances=(.05,.10)):
    """An additive margin b retains the prefix for gap+b >= 0."""
    p,arrival,gap = contrast(previous,now)
    k = previous.shape[1]
    output = np.zeros((len(NAMES),2))
    stats = []
    for j,(group,tol) in enumerate(zip((p<6,p>=6),tolerances,strict=True)):
        protect = group & (p==y)
        m = int(protect.sum())
        need = int((group&(y>=k)&(ref==y)).sum())
        margins = np.sort(-gap[group&(arrival==y)])[::-1]
        if not m:
            stats.append((0,need,len(margins),0.,0.))
            continue
        floor = np.sort(-gap[protect])[int(np.ceil((1-tol)*m))-1]
        cap = 1. if not need else margins[min(need,len(margins))-1] if len(margins) else 0.
        cutoff = .5*(floor+min(floor,cap))
        output[:,j] = .5*np.clip([floor,min(0.,cap),cutoff,cutoff],-1.,1.)
        stats.append((m,need,len(margins),floor,cap))
    # Pooled ablation shares a single weighted threshold between original and past additions.
    output[2] = np.average(output[2],weights=[r[0] for r in stats]) if any(r[0] for r in stats) else 0.
    return output,np.asarray(stats)


def advance(previous,now,bias):
    p,_,g = contrast(previous,now)
    gap = g+bias[(p>=6).astype(int)]
    return np.column_stack((loc.center(previous)+gap[:,None],loc.center(now[:,previous.shape[1]:])))


@dataclass
class Budget:
    stage: str
    bias: np.ndarray
    stats: np.ndarray

    select = staticmethod(thresholds)

    @classmethod
    def fit(cls,chain,bank):
        h = chain[-1]
        if len(chain)<2 or h.path!='S0Q0' or bank.stage!=h.version:
            raise ValueError('An observed support bank and a history are required')
        x = np.stack((bank.support.real,bank.support.imag),axis=1)
        y,ids = h.y,np.asarray(h.ids)
        prior = np.empty((len(y),len(chain[-2].names)))
        evidence = np.empty((len(y),len(h.names)))
        ref = np.empty(len(y),int)
        for tr,te in physical_folds(y,ids):
            q = held.subset(h.features,te)
            steps,readers = [],[]
            start,previous,aux = 0,None,None
            for step in chain:
                stop = len(step.names)
                ix = tr[(y[tr]>=start)&(y[tr]<stop)]
                state = held.inner_step(held.subset(h.features,ix),y[ix],ids[ix],h.fixed,steps)
                steps.append(state)
                readers.append(votes.Committee.fit(state) if start else None)
                aux = wave.Wave.append(state,x[ix],aux)
                w = aux.evaluate(x[te])[2]
                # Held proxy has four observations. Exclude the five-shot pressure fit.
                values,_,local,_ = votes.infer(steps,readers,q)
                base = values['resample']
                fused = w+.5*local
                if not start:
                    previous = 2.5*base+fused
                else:
                    now = .25*wave.fuse(base,w,True)+.75*fused
                    if stop==len(h.names):
                        prior[te],evidence[te] = previous,now
                    # Do not leak prior calibration parameters into held support scores.
                    previous = prefix.advance(previous,now,1.,1.)
                start = stop
            ref[te] = state.anchor.evaluate(q,q['z_id'],q['teacher_probs'])['parallel'].argmax(1)
        return cls(h.version,*cls.select(prior,evidence,y,ref))

    def save(self,file):
        with open(file,'xb') as stream:
            np.savez(stream,**vars(self))

    @classmethod
    def load(cls,file,h):
        with np.load(file,allow_pickle=False) as z:
            if z['stage'].item()!=h.version or h.path!='S0Q0':
                raise ValueError('Wrong raw registration state')
            return cls(h.version,z['bias'],z['stats'])


def infer(chain,policies,f,names=NAMES):
    if len(policies)!=len(chain) or not all(h.path=='S0Q0' for h in chain):
        raise ValueError('A raw support trajectory is required')
    states = [entry[0] for entry in policies]
    outputs = {}
    for j,(h,(state,rule)) in enumerate(zip(chain,policies,strict=True)):
        v,dist,local,z = wave.infer(chain[:j+1],states[:j+1],f)
        fused = state[0].evaluate(f['observed_iq'])[2]+.5*local
        if not j:
            outputs = {name:2.5*v['wave']+fused for name in names}
            continue
        if rule.stage!=h.version:
            raise ValueError('Wrong threshold stage')
        now = .25*v['wave']+.75*fused
        outputs = {name:advance(outputs[name],now,b) for name,b in zip(names,rule.bias,strict=True)}
    return outputs,dist,fused,z


def predict_one(chain,policies,mapped,names=NAMES):
    if len(mapped['teacher_probs'])!=1 or len(mapped['observed_iq'])!=1:
        raise ValueError('One received record required')
    values,dist,raw,z = infer(chain,policies,mapped,names)
    h = chain[-1]
    score = values[names[-1]]
    return dict(classes=h.names,path=h.path,coordinate_version=h.version,scores=score[0],
                raw_scores=raw[0],local_distances=np.array([dist[0,h.y==j].min() for j in range(len(h.names))]),
                group_gap=float(loc._gap(score)[0]) if len(h.names)>6 else None,
                margin=float(loc._margin(score)[0]),cohort_stability=None if z is None else float(z[0]))
