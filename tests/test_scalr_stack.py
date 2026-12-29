import json
from pathlib import Path
import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_paired_handoff as api, scalr_stack_run as run
from experiments.pamf_phase2_practical.milkr.scalr_stacking import Stacking,solve,apply,held_views
from experiments.pamf_phase2_practical.scalr_registration import Registration
from tests.test_milkr_adaptive_residual import example,fixed


def test_early_calibration_equivariance_and_one_record():
    rng = np.random.default_rng(9)
    y = np.repeat(np.arange(11),5)
    a,b,c = rng.normal(size=(3,len(y),11))
    w = solve(y,a,b,c)
    perm = rng.permutation(11)
    v = solve(np.argsort(perm)[y],a[:,perm],b[:,perm],c[:,perm])
    np.testing.assert_allclose(w,v,atol=1.e-9)
    np.testing.assert_allclose(apply(a,w,b,c)[13],apply(a[13:14],w,b[13:14],c[13:14])[0])
    np.testing.assert_allclose(apply(a+9,w,b-3,c+1),apply(a,w,b,c),atol=1.e-10)


def test_support_disjoint_and_incremental_round_trip(tmp_path):
    rng = np.random.default_rng(204)
    iq = rng.normal(size=(55,2,256))
    y = np.arange(55)//5
    ids = np.arange(55).astype(str)
    names = [str(j) for j in range(11)]
    rule = json.loads(json.dumps(dict(fixed(),ridge=.001)))
    views = [dict(example(seed,55),observed_iq=iq) for seed in (20,21)]
    def rows(lo,hi):
        return [{k:v[lo:hi] for k,v in f.items()} for f in views]
    old_views = rows(0,30)
    old = held_views(old_views,y[:30],ids[:30],rule,(6,))
    changed = [{k:v.copy() for k,v in f.items()} for f in old_views]
    for f in changed:
        f['z_id'][0] *= -1
    alt = held_views(changed,y[:30],ids[:30],rule,(6,))
    # Other records of the same deleted fold have no access to the perturbed row.
    from experiments.pamf_phase2_practical.milkr.scalr_transfer import physical_folds
    group = next(t for _,t in physical_folds(y[:30],ids[:30]) if 0 in t)
    for u,v in zip(old,alt,strict=True):
        np.testing.assert_allclose(u[group[1:]],v[group[1:]],atol=1.e-8)
    with pytest.raises(ValueError):
        held_views(old_views,y[:30],np.zeros(30),rule,(6,))
    banks = [Registration.start(names[:6],v,y[:30],ids[:30],path=p,
             version=f'aligned/{p}/B',fixed=rule,readout='neighbor')
             for p,v in zip(('S0Q0','PGT2_F'),old_views,strict=True)]
    pair = api.Dual.fit(*banks,False)
    pair.save(tmp_path,0)
    cur = Stacking.fit(api.Trust.fit(api.Continuity.fit(api.Steering.fit(api.Transfer.fit(pair,False)))))
    net = cur.append(names[6:],*rows(30,55),y[30:],ids[30:],'C')
    tr = net.previous.previous.previous.parent
    tr.base.save(tmp_path,5)
    tr.save(tmp_path/'metric-5.npz')
    net.previous.previous.previous.save(tmp_path/'steer-5.npz')
    net.previous.previous.save(tmp_path/'continuity-5.npz')
    net.previous.save(tmp_path/'trust-5.npz')
    net.save(tmp_path/'stack-5.npz')
    with pytest.raises(ValueError,match='prefix'):
        Stacking.load(tmp_path/'stack-5.npz',cur.previous)
    with pytest.raises(ValueError,match='trust'):
        api.load(tmp_path,tmp_path,n=5,split_id='C',stack_dir=tmp_path)
    other = api.load(tmp_path,tmp_path,n=5,split_id='C',steering_dir=tmp_path,
                     continuity_dir=tmp_path,trust_dir=tmp_path,stack_dir=tmp_path)
    one = api.candidates(other,*rows(5,6))
    prev = net.previous.predict_one(*rows(5,6))
    np.testing.assert_allclose(one['scores'],apply(prev['scores'],net.weight,prev['raw'],prev['restored']))
    np.testing.assert_allclose(one['direct'],apply(prev['direct'],net.direct,prev['raw']))
    assert one['arrival_start']==6 and not one['rejection_enabled']
    with pytest.raises(ValueError):
        api.candidates(other,*rows(5,7))


def test_locked_configuration_and_no_cache_mixing(tmp_path):
    cfg = json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_stack_20261230.json').read_text())
    run.check(cfg)
    for k in ('source_pair','prior_weight','recipe','gate','units'):
        with pytest.raises(ValueError):
            run.check(dict(cfg,**{k:'change'}))
    np.savez(tmp_path/'pred-0.npz',sid='other',names=np.arange(6),ids=np.arange(8))
    with pytest.raises(ValueError,match='Unmatched'):
        run.reference([tmp_path]*5,0,'wanted',np.arange(6),np.arange(8))
