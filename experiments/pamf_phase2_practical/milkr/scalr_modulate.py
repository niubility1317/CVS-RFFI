"""R40. Bound historical protection by the relative certainty of two candidates."""
import numpy as np
from . import scalr_relative as joint
from .scalr_prefix import loc, wave, votes, advance

NAMES = ('fixed_half','age_linear','age_quadratic','modulate')


def compare(previous,now,name):
    k = previous.shape[1]
    m = loc._margin(previous)
    n = loc._margin(now[:,k:])
    # Two-way softmax at temperature 1/2 with no across-observation statistics.
    challenge = .5*(1+np.tanh(n-m))
    if name=='fixed_half':
        retained = .5
    elif name=='age_linear':
        retained = 1-(6/k)*challenge
    elif name=='age_quadratic':
        retained = 1-(6/k)**2*challenge
    elif name=='modulate':
        retained = 1-challenge
    else:
        raise ValueError('Unexpected admission rule')
    return advance(previous,now,1.,retained)


def infer(chain,states,f):
    return joint.infer(chain,states,f,NAMES,compare)


def predict_one(chain,states,mapped):
    return joint.predict_one(chain,states,mapped,NAMES,compare)
