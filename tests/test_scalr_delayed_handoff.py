from pathlib import Path
import json

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_paired_handoff as api
from experiments.pamf_phase2_practical import scalr_delayed_run as job
from experiments.pamf_phase2_practical.scalr_delayed_handoff import apply,offsets
from experiments.pamf_phase2_practical.milkr.scalr_shared_budget import fit_block
from tests.test_milkr_adaptive_residual import example,fixed


def test_current_roster_and_gate():
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_delayed_live_20261230.json').read_text())
    job.check(cfg)
    for key in ('source','units','alignment','aligned','verifiers','arms','backcheck','seed'):
        with pytest.raises(ValueError):
            job.check(dict(cfg,**{key:None}))


def test_equal_corrections_only_inside_each_birth_group():
    x=np.array([0.,1.,2.,3.,4.,5.])
    y=np.arange(11,dtype=float)
    project=lambda v,r:(None,v)
    np.testing.assert_array_equal(apply([x[None]],(0.,),x,project),x)
    z=apply([x[None],y[None]],(.1,.4),y,project)
    for lo,hi,shift in ((0,6,.1),(6,11,.4)):
        observed=y[:hi]
        value=(observed-observed.mean())/observed.std()
        expected=np.tanh(.5*(np.log(np.mean(np.exp(value[lo:])))-shift))
        np.testing.assert_allclose((z-y)[lo:hi],expected)
    with pytest.raises(ValueError):
        apply([x[None]],(.1,),y,project)
    with pytest.raises(ValueError):
        apply([x[None],y[None,:10]],(.1,.4),y,project)
    with pytest.raises(ValueError):
        offsets(np.zeros((25,7)),11,None)
    with pytest.raises(ValueError):
        offsets(np.zeros((100,7)),16,None)


def test_raw_prefix_stream_matches_every_original_immutable_state():
    rng=np.random.default_rng(243)
    names=tuple(f'unit-{j}' for j in range(16))
    ids=np.array([f'support-{j}' for j in range(80)])
    iq=rng.normal(size=(82,2,256))
    features=[dict(example(s,82),observed_iq=iq) for s in (141,230)]
    def take(i,j):
        return [{k:v[i:j] for k,v in f.items()} for f in features]
    previous=None
    raw=[]
    for lo,hi in [(0,6),(6,11),(11,16)]:
        previous=fit_block(previous,names[lo:hi],np.repeat(np.arange(lo,hi),5),ids[5*lo:5*hi],
                           take(5*lo,5*hi),dict(fixed(),ridge=.001),'t'+str(hi))
        model=api.Originals.fit(previous)
        fast=api.prepare(model,cached=True)
        raw.append(previous.pair.raw)
        a,b=take(80,81)
        response=[]
        enhanced=api.candidates(fast,a,b,raw_prefixes=response)
        ref=api.candidates(fast,a,b)
        np.testing.assert_array_equal(enhanced['scores'],ref['scores'])
        assert len(response)==len(raw)
        for saved,bank in zip(response,raw,strict=True):
            target=bank.predict_one(a)
            np.testing.assert_allclose(saved[0],target['raw_scores'],rtol=1.e-7,atol=1.e-7)
        with pytest.raises(ValueError):
            api.candidates(fast,*take(80,82),raw_prefixes=[])
