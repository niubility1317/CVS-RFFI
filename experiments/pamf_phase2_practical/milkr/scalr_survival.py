"""R36: allocate original-device loss across the planned registration sequence."""
import numpy as np

from . import scalr_quantile as q
from .scalr_quantile import wave, votes

NAMES = ('reserve_floor','reserve_admit','reserve_both','survival')


def limits(k,n):
    if (k,n) not in ((6,11),(11,16),(16,26)):
        raise ValueError('Expected the registered 6/11/16/26 sequence')
    arrivals = n-k
    return .08*arrivals/20,.10*arrivals/15


class Budget(q.Budget):
    @staticmethod
    def select(previous,now,y,ref):
        old,hist = limits(previous.shape[1],now.shape[1])
        policy,stats = q.thresholds(previous,now,y,ref,(old,.10))
        both,_ = q.thresholds(previous,now,y,ref,(old,hist))
        # Lower and upper requirements conflict if old hits and new admissions
        # have overlapping margins. Compare both endpoints to the midpoint.
        protect = policy[-1].copy()
        admit = policy[-1].copy()
        if stats[0,0]:
            floor,cap = stats[0,3:]
            protect[0] = .5*np.clip(floor,-1.,1.)
            admit[0] = .5*np.clip(min(floor,cap),-1.,1.)
        return np.stack((protect,admit,both[-1],policy[-1])),stats


def infer(chain,policies,f):
    return q.infer(chain,policies,f,NAMES)


def predict_one(chain,policies,mapped):
    return q.predict_one(chain,policies,mapped,NAMES)
