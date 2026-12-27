"""Blind scores for every possible claim. A separate name lookup selects one after freeze."""
import numpy as np
from . import partial_identity as partial
from .partial_identity import DEPTH,SPACE,encode,extract
from .growth_sign import replay_inputs

VERSION='osr-named-support-1'
ARMS=(*partial.ARMS[:5],'partial_linked','named_only','named_plus')
PRIMARY='named_plus'


def parameters(params,n):
    return params[f'partial_{n}']


def all_claims(base,z,rule):
    if (z.ndim!=3 or z.shape[:2]!=(len(base),2) or rule.shape!=(2,3)
            or not np.isfinite(z).all() or not np.isfinite(rule).all() or not np.isfinite(base).all()):
        raise ValueError('Invalid claim inputs')
    raw=(z.mean(1)-rule[0,2])*rule[1,2]
    return np.stack((raw,base[:,None]+np.tanh(.5*raw)),axis=2)


def lookup(table,indices,*,width=None):
    if (table.ndim!=3 or table.shape[2] not in ((2,3) if width is None else (width,)) or indices.shape!=(len(table),)
            or indices.dtype.kind not in 'iu' or not np.isfinite(table).all()
            or np.any(indices<0) or np.any(indices>=table.shape[1])):
        raise ValueError('Missing or invalid registered name')
    return table[np.arange(len(table)),indices]


def recompute(base,z,rule,pred):
    linked=partial.adjust(base,z,rule)[:,-1]
    return np.column_stack((base,linked,lookup(all_claims(base,z,rule),pred)))


class Named(partial.Partial):
    version=VERSION

    def combine(self,prior,h,z):
        update=partial.adjust(prior[:,6],z,self.params[f'partial_{len(self.x)}'])
        return np.column_stack((prior[:,:4],update))


def cached_replay(root,cfg,state,ids):
    return replay_inputs(root,cfg,state,ids,partial.ARMS)


class Membership(partial.Membership):
    """verify_one keeps the autonomous R76 decision. verify_claim uses a supplied name."""
    version,backend=VERSION,Named
    claim_arms,claim_primary=ARMS[-2:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(parameters)

    def table(self,s,z):
        if z.shape[2]!=len(self.names):
            raise ValueError('Claim roster mismatch')
        return self.claim_rule(s[:,4],z,self.claim_parameters(self.gate.params,len(self.names)))

    def verify_all(self,feature,*,space):
        if space!=self.space or feature.shape!=(self.depth,320):
            raise ValueError('Wrong claim feature space')
        s,_,_,z=self.gate.full(feature[None])
        return self.table(s,z)[0]

    def verify_claim(self,feature,name,*,space,arm=None):
        arm=self.claim_primary if arm is None else arm
        pos=self.names.index(name)
        scores=self.verify_all(feature,space=space)
        margin=float(scores[pos,self.claim_arms.index(arm)])
        return dict(accepted=margin>=0,margin=margin,arm=arm,candidate=name,
                    output=name if margin>=0 else None,space=self.space,version=self.version)


def bind_run(root,cfg,*,arms=ARMS,controls=(0,1,2,3,4,7),space=SPACE):
    """Called by the launch owner only after all four independent tables have been written."""
    from .join_outputs import join_r88
    from experiments.pamf_phase2_practical.io import read,require
    out=root/'osr'
    head=root.parent/cfg['classifier_ref']/'practical'
    require(cfg['classifier']=='R88' and cfg['paths']==['practical'] and cfg['input_path']=='S0Q0'
            and read(out/'complete.json')['path']=='osr','Expected a completed OSR run')
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        with np.load(out/f'choices-{n}.npz',allow_pickle=False) as g, \
             np.load(head/f'pred-{n}.npz',allow_pickle=False) as f:
            idx,original=join_r88(g,f,sid,partial.ARMS)
            options=g['claims']
            require(options.shape==(len(idx),n,len(arms)-len(controls)) and str(g['space'])==space and len(g['names'])==n,
                    'Unmatched independent decision table')
            selected=np.column_stack((original[:,controls],lookup(options,idx,width=len(arms)-len(controls))))
            result={k:g[k] for k in ('ids','names','split','space','witness','evidence','predictive')}
        with (out/f'pred-{n}.npz').open('xb') as stream:
            np.savez(stream,**result,score=selected,arms=arms)
        print('NAMED_BOUND',n,len(idx),flush=True)


def verify_bound(folder,n,gate,pred,*,claim_rule=all_claims,assemble=recompute,parameters=parameters):
    """Check all candidate scores and the chosen column before truth is opened."""
    from experiments.pamf_phase2_practical.io import require
    with np.load(folder/f'choices-{n}.npz',allow_pickle=False) as original, \
         np.load(folder/f'state-{n}.npz',allow_pickle=False) as state:
        require(all(np.array_equal(original[k],gate[k]) for k in ('ids','names','space','split','witness','evidence','predictive'))
                and tuple(original['arms'])==partial.ARMS,'Changed independent predictions')
        rule=parameters(state,n)
        base=original['score'][:,4]
        z=original['predictive']
        require(np.allclose(original['claims'],claim_rule(base,z,rule)),'Invalid decision table')
        expected=np.column_stack((original['score'][:,:4],assemble(base,z,rule,pred)))
        require(np.allclose(expected,gate['score'],atol=1.e-9,rtol=1.e-9) and
                np.array_equal(expected>=0,gate['score']>=0),'Wrong named decision')
