"""R24: a common scoring rule at B and C, with variance-sensitive cohort odds."""
import numpy as np

from . import scalr_local as loc
from .scalr_resample import Committee, stability
from .scalr_cohort import rank_history

NAMES = ('aligned','odds','uncertain','admission')


def reinforce(base,samples):
    best = base.argmax(1)
    d = samples-samples[:,np.arange(len(base)),best][:,:,None]
    mean = d.mean(0)
    strength = mean/np.sqrt(mean**2+(len(d)-1)*d.var(0)+1e-10)
    return base+.35*strength


def initial(h,votes,values,raw):
    root = values['local_joint']/.2
    shared = .75*loc.center(root)+.25*loc.center(raw)/h.scales[0]
    return reinforce(shared,votes)


def compete(base,previous,raw,samples):
    """Uncertain challengers face an incumbent cost only when the incumbent is consistent."""
    cut = previous.shape[1]
    ranked = rank_history(base,raw,previous if cut>6 else previous*.2)
    for start,end in ((0,cut),(cut,base.shape[1])):
        a = ranked[:,start:end]
        z = reinforce(a,samples[:,:,start:end])
        ranked[:,start:end] = loc.center(z)+a.max(1,keepdims=True)
    left = ranked[:,:cut].argmax(1)
    right = ranked[:,cut:].argmax(1)+cut
    score = stability(samples,left,right)
    prev_conf = np.tanh(loc._margin(previous))*(previous.argmax(1)==left)
    # The 95/90 retention objectives set different costs for original and historical arrivals.
    target = np.where(left<6,.95,.90)
    penalty = np.log(target/(1-target))/4
    unresolved = (1-score**2)*prev_conf
    stable_shift = .5*score*np.abs(score)
    def apply(delta):
        out = ranked.copy()
        out[:,:cut] += delta[:,None]
        return out
    return (apply(.35*score+.25*prev_conf*(1-np.abs(score))),
            apply(stable_shift),apply(stable_shift+penalty*unresolved),score)


def infer(chain,committees,f):
    if len(chain)!=len(committees):
        raise ValueError('Expected a matched committee per stage')
    v = loc.blocks(f)
    values,dist,local = loc.point(chain[0],f,v)
    original = values['local_joint']
    prev = initial(chain[0],committees[0].evaluate(v,chain[0]),values,local)
    out = dict(aligned=prev,odds=original,uncertain=prev,admission=prev)
    z = None
    for h,committee in zip(chain[1:],committees[1:],strict=True):
        values,dist,local = loc.point(h,f,v)
        scores = values['local_joint']
        samples = committee.evaluate(v,h)
        aligned = compete(scores,out['aligned'],local,samples)[0]
        stable = compete(scores,out['uncertain'],local,samples)[1]
        ref = out['odds']
        odds = compete(scores,ref/.2 if ref.shape[1]==6 else ref,local,samples)[2]
        _,_,main,z = compete(scores,out['admission'],local,samples)
        out = dict(aligned=aligned,odds=odds,uncertain=stable,admission=main)
    return out,dist,local,z


def predict_one(chain,committees,mapped):
    if len(mapped['teacher_probs'])!=1:
        raise ValueError('One mapped record required')
    heads,distance,raw,z = infer(chain,committees,mapped)
    head = chain[-1]
    score = heads['admission']
    return dict(classes=head.names,path=head.path,coordinate_version=head.version,scores=score[0],
                raw_scores=raw[0],local_distances=np.array([distance[0,head.y==i].min() for i in range(len(head.names))]),
                group_gap=float(loc._gap(score)[0]) if len(head.names)>6 else None,
                margin=float(loc._margin(score)[0]),cohort_stability=None if z is None else float(z[0]))
