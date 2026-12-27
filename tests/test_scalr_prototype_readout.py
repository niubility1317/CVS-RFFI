from dataclasses import replace
import json

import numpy as np
import pytest

from experiments.pamf_phase2_practical.scalr_registration import Registration
from experiments.pamf_phase2_practical.scalr_raw_handoff import candidates, PrototypeReadout
from experiments.pamf_phase2_practical import scalr_raw_handoff as handoff
from tests.test_milkr_adaptive_residual import example, fixed
from tests.test_scalr_incremental import take


def test_rejects_wrong_prefix_and_does_not_modify_r70(monkeypatch):
    rng=np.random.default_rng(812)
    samples=dict(example(2027,30),observed_iq=rng.normal(size=(30,2,256)))
    names=tuple(map(str,range(6)))
    state=Registration.start(names,samples,np.arange(30)//5,np.array([f's{i}' for i in range(30)]),
        path='S0Q0',version='B',fixed=json.loads(json.dumps(dict(fixed(),ridge=.001))),readout='rephase')
    head=PrototypeReadout.fit(state)
    sample=dict(example(812,2),observed_iq=rng.normal(size=(2,2,256)).astype(np.float32))
    one=take(sample,slice(0,1))
    with pytest.raises(ValueError):
        candidates(replace(state,correct_old=False),one,prototypes=head)
    with pytest.raises(ValueError):
        candidates(state,sample,prototypes=head)
    with pytest.raises(ValueError):
        PrototypeReadout.fit(replace(state,readout='exchange'))
    ref=candidates(state,one)
    monkeypatch.setattr(handoff,'mapping',lambda *args,**kwargs:one)
    row=handoff.observed_candidates(state,one['observed_iq'][0],reader=None,bridge=None,
                                     source_classes=names,prototypes=head)
    for key in ref:
        np.testing.assert_equal(row[key],ref[key])
    np.testing.assert_allclose(row['prototype_distances']**2,
                               row['whitened_distances']**2+row['embedding_distances']**2)
    w=names.index(ref['winner'])
    other=np.delete(row['prototype_distances'],w)
    assert row['prototype_gap']==pytest.approx(other.min()-row['prototype_distances'][w])
    assert row['prototype_rival']!=ref['winner'] and row['prototype_separation']>0
