import json
from pathlib import Path
import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_continuity_run as run
from experiments.pamf_phase2_practical.milkr.scalr_continuity import contest,Continuity
from experiments.pamf_phase2_practical.milkr.scalr_pagr_fusion import Dual
from experiments.pamf_phase2_practical.milkr.scalr_paired_metric import Transfer
from experiments.pamf_phase2_practical.milkr.scalr_pool_steer import Steering
from experiments.pamf_phase2_practical.scalr_registration import Registration
from tests.test_milkr_adaptive_residual import example, fixed


def test_independent_nominations_membership_and_sign():
    ref,other = np.arange(4),np.array([2,3,0,1])
    a,b = np.array([-.1,0,.1,-.2]),np.array([1.,-2,1.,-2])
    links = run.bind_pair(a,b,ref,other)
    np.testing.assert_array_equal(links['verified_switch'][0],[0,1,0,3])
    np.testing.assert_array_equal(links['verified_switch'][1],a)
    np.testing.assert_array_equal(links['both_required'][1]>=0,(a>=0)&(b>=0))
    assert links['reference_membership'][0] is other


def test_protection_not_triggered_by_supported_arrival():
    s = np.zeros((3,16))
    s[:,11],s[:,8] = 1.1,1.
    support = np.zeros_like(s)
    support[0,11]=1.
    support[1,7]=1.
    support[2,11]=1.
    before,_,after = contest(s,s,s,np.zeros_like(s),support,support,11)
    np.testing.assert_array_equal(before.argmax(1),[11,11,11])
    np.testing.assert_array_equal(after.argmax(1),[11,8,11])
    with pytest.raises(ValueError):
        contest(s,s,s,s,s,s,16)


def test_online_and_cache_equivalence(tmp_path):
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_continuity_20261230.json').read_text())
    run.check(cfg)
    with pytest.raises(ValueError):
        run.check(dict(cfg,prior='changed'))
    rng=np.random.default_rng(89)
    iq=rng.normal(size=(55,2,256))
    names=[str(i) for i in range(11)]
    ids=np.arange(55).astype(str)
    y=np.arange(55)//5
    banks=[]
    def part(f,m,n):
        return {k:t[m:n] for k,t in f.items()}
    rule=json.loads(json.dumps(dict(fixed(),ridge=.001)))
    for path,seed in [('S0Q0',7),('PGT2_F',5)]:
        x=dict(example(seed,55),observed_iq=iq)
        banks.append(Registration.start(names[:6],part(x,0,30),y[:30],ids[:30],fixed=rule,
            path=path,version='v0',readout='neighbor'))
    old=Continuity.fit(Steering.fit(Transfer.fit(Dual.fit(*banks,False),False)))
    a,b=[part(dict(example(seed,55),observed_iq=iq),30,55) for seed in (7,5)]
    net=old.append(names[6:],a,b,y[30:],ids[30:],'n5')
    net.save(tmp_path/'c.npz')
    with pytest.raises(ValueError):
        Continuity.load(tmp_path/'c.npz',old.previous)
    new=Continuity.load(tmp_path/'c.npz',net.previous)
    qi=rng.normal(size=(4,2,256))
    a,b=[dict(example(seed,4),observed_iq=qi) for seed in (2,3)]
    v,d=new.previous.parent.predict(a,b)
    x,r,p=run.views(a,b)
    phase=new.previous.spaces['joint'].evidence(x)
    incoming=dict(s_raw=v['raw'],s_pagr=v['pagr'],
                  s_ac_direct=run.angle.add_evidence(v['direct'],phase),
                  s_steer=run.angle.add_evidence(v['transfer'],phase))
    scores,extra=new.evaluate(x,r,p,incoming)
    np.testing.assert_allclose(extra['distance'],d,atol=1.e-8)
    for index in [1,3]:
        one=net.predict_one(part(a,index,index+1),part(b,index,index+1))
        np.testing.assert_allclose(scores['continuity'][index],one['scores'],atol=1.e-7)
        np.testing.assert_allclose(scores['native'][index],one['direct'],atol=1.e-7)
