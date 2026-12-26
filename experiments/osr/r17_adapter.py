"""SCALR R17B adapter for the joint evaluation. No rejection code or score inputs."""
import json
from pathlib import Path

import numpy as np

from experiments.pamf_phase2_practical.milkr import scalr_continuous as official

VERSION = '5c91ed2bce5dd1ac13e133cd376f694871e3cd17'


class R17B:
    def __init__(self,names,states,fixed,route):
        self.names,self.states,self.fixed,self.route = tuple(names),states,fixed,route

    @classmethod
    def register(cls,names,ids,f,y,fixed,route,previous=None):
        states = previous.states if previous else []
        prefix = previous.names if previous else ()
        names = prefix+tuple(names)
        if (len(names)!=len(set(names)) or (not states and len(names)!=6) or
                not np.array_equal(y,np.repeat(np.arange(len(prefix),len(names)),5))
                or (states and (fixed!=previous.fixed or route!=previous.route))):
            raise ValueError('Invalid R17B registration prefix')
        state = official.fit(f,f['z_id'],f['teacher_probs'],y,ids,fixed,
                             states[-1] if states else None,states[0] if states else None)
        return cls(names,states+[state],fixed,route)

    def predict(self,f):
        state = self.states[-1]
        if state.decision is None:
            scores = state.evaluate(f,f['z_id'],f['teacher_probs'])['B_R']
            return scores,scores,None
        outputs,valid = state.decisions(f)
        left,right,_,_ = official.dual.r.evidence(state.core,f,state.previous_count)
        return outputs['full'],np.column_stack((left,right)),valid

    def save(self,path):
        state = self.states[-1]
        with Path(path).open('xb') as f:
            np.savez_compressed(f,version=VERSION,names=self.names,route=self.route,
                counts=[s.source.count for s in self.states],fixed=json.dumps(self.fixed),
                y=state.source.y,ids=state.source.ids,**{'f_'+k:v for k,v in state.core.features.items()})

    @classmethod
    def load(cls,path):
        # Support-only replay, no pickled objects or historical queries.
        with np.load(path,allow_pickle=False) as f:
            if str(f['version'])!=VERSION or f['counts'][-1]!=len(f['names']):
                raise ValueError('Wrong R17B snapshot')
            features = {k[2:]:f[k] for k in f.files if k.startswith('f_')}
            state,start = None,0
            for n in f['counts']:
                rows = slice(5*start,5*n)
                state = cls.register(f['names'][start:n].tolist(),f['ids'][rows],
                    {k:v[rows] for k,v in features.items()},f['y'][rows],json.loads(f['fixed'].item()),
                    str(f['route']),state)
                start = n
            return state
