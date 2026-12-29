import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_transfer_run as run
from experiments.pamf_phase2_practical import scalr_transfer_score as scoring
from experiments.pamf_phase2_practical.milkr import scalr_paired_metric as model
from tests.test_milkr_adaptive_residual import example, fixed


def test_transfer_rejects_inconsistent_bindings_and_truth(tmp_path):
    config = json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_transfer_20261230.json').read_text())
    run.check(config)
    for change in [dict(units=config['units'][1:]),dict(aligned='other'),
                   dict(osr='other'),dict(shots=4),dict(gate='unknown')]:
        with pytest.raises(ValueError):
            run.check(dict(config,**change))
    with pytest.raises(FileNotFoundError):
        scoring.score(config,{},tmp_path)
    ids = np.array([8,6])
    names = ['a','b']
    pred = {k:np.array([0,1]) for k in run.ALL}
    d = dict(space='aligned-prepared-v1',split='s',names=names,ids=ids,
             scores=np.arange(8).reshape(2,2,2),arms=['control','primary'])
    assert run.bind_osr(d,ids,names,'s',pred,'primary')['gate_raw'].tolist()==[1,7]
    for change in (dict(ids=ids[::-1]),dict(names=names[::-1]),dict(split='s0')):
        with pytest.raises(ValueError):
            run.bind_osr(dict(d,**change),ids,names,'s',pred,'primary')


def test_disjoint_covariance_keeps_all_class_prototypes():
    rng = np.random.default_rng(404)
    x = rng.normal(size=(20,22))
    x /= np.linalg.norm(x,axis=1,keepdims=True)
    y = np.repeat(np.arange(5),4)
    selected = y<2
    g = x@x.T
    op = model.Metric.fit(g,y,selected)
    # Compare the sample-space routine against a feature-space inverse.
    r = x[:8]-x[:8].reshape(2,4,22).mean(1).repeat(4,axis=0)
    w = np.linalg.inv(np.eye(22)+r.T@r/op.step)
    h = x-x[:8].mean(0)
    m = h.reshape(5,4,22).mean(1)
    v = h@w@m.T/np.sqrt(((m@w)*m).sum(1)*((h@w)*h).sum(1,keepdims=True))
    np.testing.assert_allclose(op.evidence(g),v,atol=1e-8)
    assert np.all(op.remove[8:]==0) and np.all(op.origin[8:]==0)
    selected[3] = False
    with pytest.raises(ValueError):
        model.Metric.fit(g,y,selected)


def test_append_query_independence_and_reload(tmp_path):
    rng = np.random.default_rng(11)
    iq = rng.normal(size=(55,2,256))
    f,g = [dict(example(k,55),observed_iq=iq) for k in (3,4)]
    y = np.repeat(np.arange(11),5)
    names = list(map(str,range(11)))
    ids = np.array([f'x_{i}' for i in range(55)])
    def take(d,start,stop):
        return {k:v[start:stop] for k,v in d.items()}
    rule = json.loads(json.dumps(dict(fixed(),ridge=.001)))
    a,b = [run.prev.Registration.start(names[:6],take(t,0,30),y[:30],ids[:30],path=mode,
        version='v0'+mode,fixed=rule,readout='neighbor') for t,mode in [(f,'S0Q0'),(g,'PGT2_F')]]
    first = model.Transfer.fit(run.prev.Dual.fit(a,b,False))
    second = first.append(names[6:],take(f,30,None),take(g,30,None),y[30:],ids[30:],'test')
    assert len(first.base.raw.methods[-1].names)==6
    second = model.Transfer.fit(second.base)
    second.save(tmp_path/'s.npz')
    with pytest.raises(ValueError):
        model.Transfer.load(tmp_path/'s.npz',first.base)
    net = model.Transfer.load(tmp_path/'s.npz',second.base)
    w = rng.normal(size=(3,2,256))
    x,z = [dict(example(k,3),observed_iq=w) for k in (5,6)]
    h = second.base.raw.methods[-1]
    ref = run.fit_r42(h.features,h.y,np.asarray(h.ids),fixed=rule)
    values,distances = run.infer(second,ref,x,z)
    assert set(values)==set(run.ALL)
    one = net.predict_one(take(x,0,1),take(z,0,1))
    np.testing.assert_allclose(values['transfer'][0],one['scores'],atol=1e-8)
    np.testing.assert_allclose(distances[0],one['distances'],atol=1e-8)
    np.testing.assert_allclose(values['direct'],second.predict(x,dict(x))[0]['direct'],atol=1e-8)
    with pytest.raises(ValueError):
        net.predict(x,dict(z,observed_iq=w+.01))
