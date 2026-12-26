import json
import numpy as np
import pytest

from experiments.pamf_phase2_practical.milkr import scalr_local as m
from tests.test_milkr_adaptive_residual import example, fixed
from tests.test_scalr_incremental import take


def test_support_metric_only_depends_on_selected_contrasts():
    rng = np.random.default_rng(240)
    q = m.blocks(example(777,7))
    z = m.blocks(example(935,55))
    y = np.repeat(np.arange(11),5)
    other = z.copy()
    other[(y<6)&(y%2==0)] = rng.normal(size=(15,6,384))
    left, right = m.derive(m.affinity(z,z),y,'layer_joint0'),m.derive(m.affinity(other,other),y,'layer_joint0')
    assert left[1]==right[1]==[32]*6
    # An unchanged vector keeps the same inner product with each query in the held metric.
    a = m.affinity(q,z)@left[0]
    b = m.affinity(q,other)@right[0]
    np.testing.assert_allclose(a[:,:,30:],b[:,:,30:],atol=1e-8)


def test_local_replay_and_one_record(tmp_path):
    f = example(377,55)
    ids = np.array([f's{j}' for j in range(55)])
    names = tuple(f't{j}' for j in range(11))
    y = np.repeat(np.arange(11),5)
    rule = json.loads(json.dumps(dict(fixed(),ridge=.001)))
    chain = []
    for i,(lo,hi) in enumerate(((0,30),(30,55))):
        part = take(f,slice(lo,hi))
        h = m.Step.register(names[:hi//5],part,y[lo:hi],ids[lo:hi],'S0Q0',str(i),rule,chain)
        file = tmp_path/f'{i}.npz'
        h.save(file)
        loaded = m.Step.load(file,chain)
        q = example(277,9)
        out = m.infer(chain+[h],q)[0]
        assert set(out)==set(m.ARMS+m.HELD)
        one = m.predict_one(chain+[loaded],take(q,slice(0,1)))
        np.testing.assert_allclose(one['scores'],out['local_full'][0],atol=1e-8)
        assert one['local_distances'].shape==(hi//5,)
        chain.append(loaded)
    with pytest.raises(ValueError):
        m.Step.load(file,[])
    with pytest.raises(ValueError):
        m.Step.register(names,part,y[30:],ids[:25],'S0Q0','2',rule,chain[:1])
    with pytest.raises(ValueError):
        m.Step.register(names,part,y[30:],ids[30:],'S1Q1','2',rule,chain[:1])
