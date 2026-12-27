"""Read-only raw, single-observation signals for a downstream rejection owner."""
import numpy as np

from .milkr.prior_fusion import head_columns
from .milkr.scalr_budget import Budget, spectral
from .scalr_shared_run import mapping


def _block(state,mapped):
    if state.readout not in ('spectral','guard','subband','witness','cycle','coherent','endorse','periodic','revision','quorum','rephase','exchange') or state.methods[-1].path!='S0Q0':
        raise ValueError('Expected an observed spectral registration')
    output = state.predict_one(mapped)
    if state.readout in ('subband','witness','cycle','coherent','endorse','periodic','revision','quorum','rephase','exchange'):
        return output,output['raw_scores']
    if len(state.methods)==1:
        return output,output['scores']
    banks = tuple(zip(state.waves,state.policies,state.corrections,strict=True))
    current = spectral.wave.infer(state.methods,banks,mapped)[0]['wave'][0]
    extra = state.frontiers[-1].evaluate(mapped['observed_iq'])[0][:,0]
    before = .25*current+.75*output['raw_scores']+.5*extra.mean(0)
    return output,before


def candidates(state,mapped):
    """Retain the exact trained closed-set function. No calibration or acceptance decision."""
    if len(mapped['observed_iq'])!=1 or len(mapped['teacher_probs'])!=1:
        raise ValueError('One mapped observation required')
    single = isinstance(state,Budget) and state.k==1
    if single:
        item = state.blocks[-1]
        names,version = state.names,state.version
        values = state.evaluate(mapped)
        raw = item.scores(mapped,None)
        x = spectral.wave.project(mapped['observed_iq'])
        distances = (1-item.cross(x,item.x).mean(0))[:,np.argsort(item.source.source.y)]
        prev = len(state.blocks[-2].x) if len(state.blocks)>1 else None
        stability = None
    else:
        blocks = state.blocks if isinstance(state,Budget) else (state,)
        rows,before = zip(*[_block(block,mapped) for block in blocks],strict=True)
        names = rows[0]['classes']
        if not all(tuple(r['classes'])==tuple(names) for r in rows):
            raise ValueError('Incompatible block class tables')
        version = state.version if isinstance(state,Budget) else rows[0]['coordinate_version']
        values = np.stack([r['scores'] for r in rows])
        raw = np.stack(before)
        distances = np.stack([r['local_distances'] for r in rows])
        hist = blocks[0].methods
        prev = len(hist[-2].names) if len(hist)>1 else None
        stability = float(np.mean([r['cohort_stability'] for r in rows])) if prev else None
    score = values.mean(0)
    order = tuple(sorted(range(len(score)),key=lambda i:(-score[i],names[i])))
    def gap(cut):
        return float(score[:cut].max()-score[cut:].max()) if cut else None
    extra = {}
    if not isinstance(state,Budget) and state.readout=='exchange':
        extra = {k:rows[0][k] for k in ('prototype_distances','prototype_gap','prototype_rival',
                                       'prototype_separation','prototype_kind','correct_old')}
    return dict(**extra,path='S0Q0',readout=state.readout if not isinstance(state,Budget) else f'budget-K{state.k}',
                classes=names,coordinate_version=version,candidate_order=order,winner=names[order[0]],
                scores=score,raw_scores=raw.mean(0),block_scores=values,block_raw_scores=raw,
                local_distances=distances.min(0),block_distances=distances,
                distance_kind='one_minus_mean_projection' if single else 'local_joint',
                group_gap=gap(6) if prev else None,arrival_start=prev,arrival_gap=gap(prev),
                margin=float(score[order[0]]-score[order[1]]),
                block_winner_fraction=float(np.mean(values[:,order[0]]==values.max(1))),
                cohort_stability=stability,rejection_enabled=False)


def observed_candidates(state,iq,*,reader,bridge,source_classes):
    """Map one fixed received IQ directly through the frozen matched raw projection."""
    names = state.names if isinstance(state,Budget) else state.methods[0].names
    if iq.shape!=(2,256) or iq.dtype!=np.float32 or not np.isfinite(iq).all():
        raise ValueError('Expected one float32 received block')
    columns = head_columns(list(source_classes),list(names[:6]))
    features = mapping(reader,bridge,None,columns,iq[None],1,include_wave=True)
    return candidates(state,features)
