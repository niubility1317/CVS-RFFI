"""Estimate session nuisance axes from frozen second moments, never from ground records."""
import json

import numpy as np

from . import registration_wccn as w
from .compact_bank import WIDTHS
from .portable import Membership as BaseMembership
from .spectral import SPACE, DEPTH, extract
from .precision import SPACE as SOURCE_SPACE

VERSION = 'osr-wisig-day-subspace-1'
ARMS = ('quartet', 'peak_event', 'center', 'center_event',
        'projection', 'projection_event', 'day_soft', 'day_event')
PRIMARY = 'day_event'
# 4 receivers x 6 identities, 3 balanced dates -> at most 48 date contrasts.
RANK = 4*6*(3-1)
TOTAL = sum(WIDTHS)*2


def covariance(factor, trace):
    """r34 exported A=L^-T with LL^T=I+active*C/tr(C), including zero padding."""
    if not np.isfinite(trace) or trace<=0 or not np.isfinite(factor).all():
        raise ValueError('Nonfinite or missing source moment')
    inverse = np.linalg.inv(factor.astype(float))
    matrix = inverse.T@inverse - np.eye(len(factor))
    active = int(round(np.trace(matrix)))
    if not 0 < active <= len(factor) or abs(np.trace(matrix)-active)>.01:
        raise ValueError('Wrong standardized moment scale')
    return matrix*(trace/active), active


def modes(maps, traces):
    # Historical repeat_with_day = (23/24)*repeat + observed variance of 24-packet means.
    # Subtract repeat exactly once to remove the mean's residual noise, then project to PSD.
    within, active = covariance(maps[0],traces[0])
    total, _ = covariance(maps[1],traces[1])
    values, vectors = np.linalg.eigh(total-within)
    # Ignore modes below the floating-point error scale of the two reconstructed moments.
    tolerance = np.finfo(maps.dtype).eps*len(within)*max(traces)
    keep = np.flatnonzero(values>tolerance)[::-1][:RANK]
    ratio = values[keep]/(traces[0]/active)
    return vectors[:,keep].T, ratio


def summarize(folder, cfg):
    info = json.loads((folder/'frozen.json').read_text(encoding='utf8'))
    meta = info['encoder_training']
    if (info['model']!='precision' or info['parent']!=cfg['parent'] or info['seed']!=cfg['pair_seed']
            or info['source']!=cfg['source_bank'] or info['path']!='paired'
            or info['target_reads'] or info['query_reads'] or info['OE_TX_read'] or info['OE_rows']
            or meta['training_receivers']!=[1,3,4,6] or meta['rows']!=1728
            or meta['trace_columns']!=['repeat','repeat_with_day']):
        raise ValueError('Different ground measurement contract')
    with np.load(folder/'metric.npz',allow_pickle=False) as f:
        if str(f['space'])!=SOURCE_SPACE or f['maps'].shape!=(2,16,320,320):
            raise ValueError('Wrong frozen ground moment space')
        maps = f['maps']
    axes = np.zeros((RANK,TOTAL),np.float32)
    strength = np.zeros((16,RANK),np.float32)
    start = 0
    for i, width in enumerate(WIDTHS*2):
        v, r = modes(maps[:,i,:width,:width],meta['trace'][i])
        axes[:len(r),start:start+width] = v
        strength[i,:len(r)] = r
        start += width
    return dict(axes=axes,strength=strength)


def check(params):
    a,r = params['axes'],params['strength']
    if (a.shape!=(RANK,TOTAL) or r.shape!=(16,RANK) or not np.isfinite(a).all()
            or not np.isfinite(r).all() or (r<0).any()):
        raise ValueError('Invalid session statistic')


def mapping(params, shots, hard):
    # Independent packet errors average down. One date effect is shared by all K supports.
    result = []
    start = j = 0
    for index, width in w.VIEWS:
        if width==64:  # C8 projections are unchanged.
            result.append((np.empty((0,width)),np.empty(0),1.))
            continue
        r = params['strength'][j].astype(float)
        active = r>0
        directions = params['axes'][active,start:start+width].astype(float)
        gain = np.zeros(active.sum()) if hard else (1+2*r[active]/(1+1/shots))**(-.5)
        result.append((directions,gain-1.,0.))
        start += width
        j += 1
    return tuple(result)


class DaySpace(w.Registration):
    version = VERSION

    @staticmethod
    def comparisons(bank, params):
        check(params)
        table = params['table']
        return (w.Comparison(bank,table),
                w.Comparison(bank,table,mapping(params,bank.shape[1],True)),
                w.Comparison(bank,table,mapping(params,bank.shape[1],False)))

    @classmethod
    def load(cls,path):
        state = super().load(path)
        with np.load(path,allow_pickle=False) as f:
            state.params.update(axes=f['axes'], strength=f['strength'])
        check(state.params)
        return state


class Membership(BaseMembership):
    space, version, depth, arms, primary, backend = SPACE, VERSION, DEPTH, ARMS, PRIMARY, DaySpace

    def identity_scores(self, h, arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
