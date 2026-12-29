import json
from pathlib import Path
import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_corroborate_run as run, scalr_paired_handoff as api
from experiments.pamf_phase2_practical.milkr import scalr_corroboration as c
from experiments.pamf_phase2_practical.milkr.scalr_cohort import subset
from experiments.pamf_phase2_practical.scalr_registration import Registration
from experiments.pamf_phase2_practical.milkr.scalr_background import Background
from experiments.pamf_phase2_practical.milkr.scalr_spectral_domain import SpectralDomain
from experiments.pamf_phase2_practical.milkr.scalr_prefix_evidence import PrefixEvidence
from experiments.pamf_phase2_practical.milkr.scalr_originals import Originals
from tests.test_milkr_adaptive_residual import example,fixed


def test_same_group_and_peak_and_opposing_witness():
    base = np.zeros((5,11))
    base[:,2],base[:,7],base[:,8] = .6,.82,.8
    base[0,2] = .82
    base[1,2] = .9
    physical = np.zeros_like(base)
    other = physical.copy()
    physical[:,8] = 1.
    other[:,8] = 1.
    other[2,9] = 2.
    after = c.rerank(base,physical,other)
    np.testing.assert_array_equal(after[:,:6],base[:,:6])
    np.testing.assert_array_equal(after[:,6:].max(1),base[:,6:].max(1))
    np.testing.assert_array_equal(after.argmax(1),[2,2,7,8,8])
    np.testing.assert_array_equal(after[0],base[0])
    with pytest.raises(ValueError):
        c.rerank(base,physical,other[:,:8])


def test_no_cross_record_product(monkeypatch):
    x = np.zeros((1,2))
    row = np.array([[.9,.1,.1,.1,.1, .6,.6,.6,.6,.6]])
    neural = np.array([[-1.,1.,0.,0.,0., .8,.8,.8,.8,.8]])
    monkeypatch.setattr(c,'views',lambda a,b:(x,x,x))
    monkeypatch.setattr(c,'gram',lambda a,b:(row,))
    monkeypatch.setattr(c,'similarity',lambda a,b:neural)
    m,j,t = c.witnesses((np.zeros((10,2)),x,x),np.arange(10)//5,{}, {})
    np.testing.assert_allclose(m,[[.9,.6]])
    np.testing.assert_allclose(j,[[.1,.54]])
    np.testing.assert_allclose(t,j)


@pytest.mark.parametrize('kind',[c.Corroboration,c.Guarded,Background,SpectralDomain,PrefixEvidence,Originals])
def test_same_in_batch_and_single_and_direct_independent(tmp_path,kind):
    rng = np.random.default_rng(806)
    iq = rng.normal(size=(55,2,256))
    y = np.arange(55)//5
    ids = np.arange(55).astype(str)
    classes = [f'd{j}' for j in range(11)]
    rule = dict(fixed(),ridge=.001)
    sides = []
    for path,seed in [('S0Q0',5),('PGT2_F',9)]:
        f = dict(example(seed,55),observed_iq=iq)
        bank = Registration.start(classes[:6],subset(f,np.arange(30)),y[:30],ids[:30],
                                  fixed=rule,path=path,version=f'aligned/{path}/B',readout='neighbor')
        sides.append(bank.append(classes[6:],subset(f,np.arange(30,55)),y[30:],ids[30:],
                                 version=f'aligned/{path}/C'))
    parent = api.Transfer.fit(api.Dual.fit(*sides,False),False)
    early = api.Trust.fit(api.Continuity.fit(api.Steering.fit(parent)))
    model = api.Memory(api.Stacking(early,np.array([.01,-.1]),np.array([.08])))
    net = kind.fit(model)
    dst = tmp_path/'match.npz'
    net.save(dst)
    net = kind.load(dst,model)
    other_kind = c.Guarded if kind==c.Corroboration else c.Corroboration
    with pytest.raises(ValueError):
        other_kind.load(dst,model)
    qi = rng.normal(size=(3,2,256))
    a,b,b2 = [dict(example(i,3),observed_iq=qi) for i in (56,63,78)]
    x = [model.predict_one(subset(a,[j]),subset(b,[j])) for j in range(3)]
    s,t = (np.stack([one[k] for one in x]) for k in ('scores','direct'))
    batch,aux = net.evaluate(a,b,s,t)
    other,_ = net.evaluate(a,b2,s,t)
    np.testing.assert_allclose(other[net.direct_key],batch[net.direct_key])
    single = api.candidates(net,subset(a,[1]),subset(b,[1]))
    np.testing.assert_allclose(single['scores'],batch[net.primary][1],atol=1.e-7)
    np.testing.assert_allclose(single['paired_match'],aux['paired_match'][1],atol=1.e-7)
    with pytest.raises(ValueError):
        net.predict_one(a,b)


def test_matching_source_is_required():
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_corroborate_20261230.json').read_text())
    run.check(cfg)
    for k in ('calibration','memory_source','units','gate','alignment','recipe'):
        with pytest.raises(ValueError):
            run.check(dict(cfg,**{k:'other'}))


def test_guard_is_asymmetric_and_covers_ties():
    s = np.zeros((5,16))
    s[:,7] = 3.
    s[1,13] = 4.
    s[3,13] = 3.
    s[4,3] = 8.
    after = s.copy()
    after[[0,3,4],13] = 5.
    after[1,8] = 5.
    after[2,10] = 5.
    out = c.preserve(s,after,11)
    assert list(out.argmax(1))==[7,8,10,7,3]
    np.testing.assert_array_equal(out[:,:6],s[:,:6])
    np.testing.assert_array_equal(c.preserve(s,after,6),after)
    with pytest.raises(ValueError):
        c.preserve(s,after,16)
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_guarded_20261230.json').read_text())
    run.check(cfg)
    for key in ('units','memory_source','gate','solver'):
        with pytest.raises(ValueError):
            run.check(dict(cfg,**{key:'other'}))
