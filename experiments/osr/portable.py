"""Classifier-free open-set membership. Inputs are frozen frontend features and enrollment only."""
from pathlib import Path

import numpy as np
from scipy.special import expit,softmax

from .expansion import mixture
from .transition import Transition,ARMS,PRIMARY,VERSION

SPACE = 'pamf-f0-2701-orbit-cca-r69-paired-v1'


class Membership:
    """The decision is final before any identity proposal exists."""
    def __init__(self,names,ids,gate):
        self.names,self.ids,self.gate = tuple(names),tuple(ids),gate
        if (len(names)!=len(gate.x) or len(set(names))!=len(names) or len(ids)!=5*len(names)
                or len(set(ids))!=len(ids)):
            raise ValueError('Invalid enrollment, duplicate device or repeated physical record')

    @classmethod
    def register(cls,names,ids,features,previous=None,params=None,*,space):
        if space!=SPACE or len(names)!=len(features) or len(ids)!=5*len(names):
            raise ValueError('Wrong paired feature space or enrollment size')
        prior = None
        if previous is not None:
            names,ids = previous.names+tuple(names),previous.ids+tuple(ids)
            prior = previous.gate
        return cls(names,ids,Transition.register(features,prior,params))

    def scores(self,features,*,space):
        if space!=SPACE or features.ndim!=3 or features.shape[1:]!=(43,320):
            raise ValueError('Incompatible feature space')
        return self.gate.scores(features)

    def verify_one(self,feature,*,space,arm=PRIMARY):
        s,h = self.scores(feature[None],space=space)
        margin = float(s[0,ARMS.index(arm)])
        return dict(accepted=margin>=0,margin=margin,arm=arm,version=VERSION,space=SPACE,
                    identities=self.names,evidence=h[0].tolist())

    @staticmethod
    def attach(decision,identity):
        """Optional presentation layer. The caller supplies a device name, never a logit column."""
        i = decision['identities'].index(identity)
        h = np.asarray(decision['evidence'])
        p = float(expit(mixture(h[None])[0]))
        hit = p*float(softmax(h)[i])
        return dict(decision,candidate=identity,output=identity if decision['accepted'] else None,
                    proxy=dict(correct=hit,wrong=p-hit,unknown=1-p))

    def save(self,path):
        g = self.gate
        with Path(path).open('xb') as f:
            np.savez(f,version=VERSION,space=SPACE,names=self.names,ids=self.ids,
                     support=g.x,counts=g.counts,cuts=g.cuts,audit=g.audit,**g.params)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f['space'])!=SPACE:
                raise ValueError('Wrong paired frontend version')
            return cls(f['names'].tolist(),f['ids'].tolist(),Transition.load(path))
