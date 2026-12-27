"""Raw-only P2 budget extension. Disjoint blocks at K>5 and no within-class whitening at K=1."""
from dataclasses import dataclass
import json

import numpy as np

from . import scalr_spectral as spectral, scalr_oneshot as single
from .scalr_cohort import subset
from ..scalr_registration import Registration

SESSIONS = (0,2,5,10,20)


def standard(scores):
    centered = scores-scores.mean(1,keepdims=True)
    return centered/np.maximum(1e-8,np.sqrt((centered**2).mean(1,keepdims=True)))


@dataclass(frozen=True)
class One:
    source: object
    x: np.ndarray
    coef: tuple

    @classmethod
    def add(cls,f,y,ids,rule,previous):
        features = dict(f)
        x = spectral.wave.project(features.pop('observed_iq'))
        source = single.fit(features,features['z_id'],features['teacher_probs'],y,ids,rule,
                            None if previous is None else previous.source)
        if previous is not None:
            x = np.vstack([previous.x,x])
        g = cls.cross(x,x)
        # K1: use only centered kernel ridge. Every identity has zero residual degrees of freedom.
        w,b = spectral.wave.fit_operators(g,source.source.y,())
        return cls(source,x,(w,b))

    @staticmethod
    def cross(a,b):
        return np.concatenate([spectral.wave.kernels(a,b),spectral.gram(spectral.views(a),spectral.views(b))])

    def scores(self,f,previous):
        features = dict(f)
        x = spectral.wave.project(features.pop('observed_iq'))
        conditional = self.source.evaluate(features,features['z_id'],features['teacher_probs'])['full']
        signals = spectral.wave.evidence(self.cross(x,self.x),*self.coef)[:,0]
        a,b,c,d = map(standard,signals)
        now = standard(conditional)+.5*(a+b)
        extra = np.stack([c,d])
        if previous is None:
            return now+.5*extra.mean(0)
        return spectral.update(previous,now,extra,'spectral')


def groups(labels,k):
    groups_y = np.unique(labels)
    if k not in (1,5,10,20) or not np.array_equal(labels,np.repeat(groups_y,k)):
        raise ValueError('Require exact class-major physical blocks')
    step = min(k,5)
    positions = np.arange(len(labels)).reshape(len(groups_y),k)
    return tuple(positions[:,i:i+step].reshape(-1) for i in range(0,k,step))


@dataclass(frozen=True)
class Budget:
    k: int
    names: tuple
    rule: dict
    blocks: tuple
    version: str
    readout: str = "spectral"

    @classmethod
    def extend(cls,previous,k,names,mapped,labels,ids,rule,version,*,readout="spectral"):
        if readout not in ("spectral","neighbor") or (previous and previous.readout!=readout):
            raise ValueError("Inconsistent budget readout")
        nold = len(previous.names) if previous else 0
        if (previous and (previous.k!=k or previous.rule!=rule or previous.version==version)
                or not previous and len(names)!=6 or set(names).intersection(previous.names if previous else ())
                or len(set(names))!=len(names)
                or not np.array_equal(labels,np.repeat(np.arange(nold,nold+len(names)),k))):
            raise ValueError('Expected new, consecutively registered identities only')
        ids = np.asarray(ids).astype(str)
        if len(set(ids))!=len(labels) or len(ids)!=len(labels):
            raise ValueError('Reused observation')
        if previous:
            seen = (previous.blocks[-1].source.source.ids if k==1 else
                    [i for block in previous.blocks for i in block.methods[-1].ids])
            if set(ids).intersection(seen):
                raise ValueError('Support already registered')
        if k==1:
            prior = previous.blocks if previous else ()
            model = One
            if readout=='neighbor':
                from .scalr_neighbor_one import OneNeighbor
                model = OneNeighbor
            value = model.add(mapped,labels,ids,rule,prior[-1] if prior else None)
            blocks = prior+(value,)
        else:
            result = []
            for j,ix in enumerate(groups(labels,k)):
                data = (names,subset(mapped,ix),labels[ix],ids[ix])
                stage = version+'/part'+str(j)
                if previous:
                    state = previous.blocks[j].append(*data,version=stage)
                else:
                    state = Registration.start(*data,path='S0Q0',version=stage,fixed=rule,readout=readout)
                result.append(state)
            blocks = tuple(result)
        return cls(k,(previous.names if previous else ())+tuple(names),rule,blocks,version,readout)

    def evaluate(self,mapped):
        if self.k==1 and self.readout=='neighbor':
            x = spectral.wave.project(mapped['observed_iq'])
            out = base = prior = None
            for state in self.blocks:
                out,base,prior = state.step(mapped,x,out,base,prior)
            return out
        if self.k==1:
            out = None
            for state in self.blocks:
                out = state.scores(mapped,out)
            return out
        predictions = []
        for state in self.blocks:
            banks = tuple(zip(state.waves,state.policies,state.corrections,strict=True))
            args = tuple(zip(banks,state.frontiers,strict=True))
            if self.readout=='neighbor':
                from . import scalr_renew
                values = scalr_renew.infer(state.methods,args,mapped,only='neighbor',primary='neighbor')
                predictions.append(values[0]['neighbor'])
            else:
                predictions.append(spectral.infer(state.methods,args,mapped)[0]['spectral'])
        return np.mean(predictions,axis=0)

    def predict_one(self,mapped):
        if len(mapped['observed_iq'])!=1:
            raise ValueError('Expected one observed record')
        score = self.evaluate(mapped)[0]
        order = tuple(sorted(range(len(score)),key=lambda i:(-score[i],self.names[i])))
        return dict(classes=self.names,winner=self.names[order[0]],candidate_order=order,
                    scores=score,coordinate_version=self.version,rejection_enabled=False)

    def predict_received(self,iq,*,reader,bridge,source_classes):
        from ..scalr_shared_run import mapping
        from .prior_fusion import head_columns
        if iq.shape!=(2,256) or iq.dtype!=np.float32 or not np.isfinite(iq).all():
            raise ValueError('Expected a raw float32 record')
        columns = head_columns(list(source_classes),list(self.names[:6]))
        return self.predict_one(mapping(reader,bridge,None,columns,iq[None],1,include_wave=True))

    def save_delta(self,folder,features,labels,ids):
        """Replay checkpoint with just this stage's new support, no query or restored signal."""
        n = len(self.names)-6
        path = folder/f'support-{n}.npz'
        with path.open('xb') as stream:
            np.savez_compressed(stream,k=self.k,readout=self.readout,names=self.names,rule=json.dumps(self.rule),version=self.version,
                                y=labels,ids=np.asarray(ids).astype(str),**{'f_'+k:v for k,v in features.items()})
        return path.stat().st_size

    @classmethod
    def load(cls,folder,n=20):
        from pathlib import Path
        if n not in SESSIONS:
            raise ValueError('Invalid registration prefix')
        state = None
        for count in SESSIONS:
            # The reverse replay shares the same B checkpoint.
            directory = Path(folder)
            if not count and directory.name=='reverse':
                directory = directory.parent/'forward'
            with np.load(directory/f'support-{count}.npz',allow_pickle=False) as z:
                names = tuple(z['names'].tolist())
                old = state.names if state else ()
                if names[:len(old)]!=old or len(names)!=6+count:
                    raise ValueError('Replay class table mismatch')
                f = {key[2:]:z[key] for key in z.files if key.startswith('f_')}
                state = cls.extend(state,int(z['k']),names[len(old):],f,z['y'],z['ids'],
                                   json.loads(z['rule'].item()),z['version'].item(),
                                   readout=z['readout'].item() if 'readout' in z else 'spectral')
            if count==n:
                return state
