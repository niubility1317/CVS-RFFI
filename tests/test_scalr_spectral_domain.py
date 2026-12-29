import json
from pathlib import Path
import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_corroborate_run as run
from experiments.pamf_phase2_practical.milkr.scalr_spectral_domain import Bands,unit,refine


def test_registration_per_packet_phase_and_query_batch_invariance():
    rng=np.random.default_rng(845)
    def draws(n):
        return unit(rng.normal(size=(5,n,8))+1j*rng.normal(size=(5,n,8)))
    w,q=draws(55),draws(4)
    y=np.arange(55)//5
    model=Bands.fit(w,y,y<11)
    phase=np.exp(1j*rng.uniform(-np.pi,np.pi,size=(5,len(y),1)))
    rotated=Bands.fit(w*phase,y,y<11)
    np.testing.assert_allclose(model.weight,rotated.weight,atol=1.e-10)
    batch=model.match(q)
    single=rotated.match(q[:,2:3]*np.exp(.4j))
    for val,one in zip(batch[:2],single[:2],strict=True):
        np.testing.assert_allclose(one,val[2:3],atol=1.e-8)
    no_new=Bands.fit(w,y,y<6)
    other=w.copy()
    other[:,y>=6]=draws(25)
    ref=Bands.fit(other,y,y<6)
    np.testing.assert_allclose(no_new.weight,ref.weight)
    np.testing.assert_allclose(no_new.transform,ref.transform)
    with pytest.raises(ValueError):
        Bands.fit(w,y,np.arange(len(y))!=1)


def test_local_order_preserves_group_maxima_and_ties():
    rng=np.random.default_rng(617)
    initial=rng.normal(size=(20,26))
    peak=rng.uniform(size=initial.shape)
    initial[0,1]=initial[0,12]=7.
    out=refine(initial,peak)
    np.testing.assert_array_equal(out[:,:6],initial[:,:6])
    np.testing.assert_array_equal(out[:,6:].max(1),initial[:,6:].max(1))
    np.testing.assert_array_equal(out[0],initial[0])
    np.testing.assert_array_equal(refine(initial[:,:6],peak[:,:6]),initial[:,:6])


def test_reject_modified_parent():
    c=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_spectral_domain_20261230.json').read_text())
    run.check(c)
    for key in ('units','memory_source','solver','gate','alignment','cached'):
        with pytest.raises(ValueError):
            run.check(dict(c,**{key:'mismatched'}))
