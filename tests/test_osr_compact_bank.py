import numpy as np
import pytest

from experiments.osr import compact_bank as m
from experiments.osr.compact_summary import collect


def data():
    rng=np.random.default_rng(48)
    x=rng.normal(size=(8,5,m.WIDTH)).astype('f')
    return x,rng.normal(size=m.WIDTH).astype('f')*.01


def test_export_reads_only_aggregate():
    class Aggregate:
        def __init__(self):
            self.keys=[]
        def __getitem__(self,key):
            self.keys.append(key)
            name,route = key[3:].split('_mean_')
            assert key==f'C8_{name}_mean_{route}' and route in ('raw','restored')
            return np.zeros(m.WIDTHS[m.KEYS.index(name)])
        def __enter__(self):
            return self
        def __exit__(self,*exc):
            pass
    from unittest.mock import patch
    store=Aggregate()
    with patch.object(np,'load',return_value=store):
        z=collect('aggregate-archive')
    assert len(set(store.keys))==len(store.keys)==16
    assert z.shape==(4288,) and z.nbytes==17152


def test_centroid_only_load_extend_and_no_replay(tmp_path):
    x,origin=data()
    names=list('abcdefgh')
    first=m.register(names[:6],x[:6],space=m.SPACE,origin=origin)
    f=tmp_path/'a.npz'
    first.save(f)
    with np.load(f,allow_pickle=False) as record:
        assert set(record.files)=={'version','space','names','origin','centers','radius','mode'}
        assert record['centers'].shape==(6,m.WIDTH)
    state=m.Bank.load(f)
    new=m.register(names[6:],x[6:],space=m.SPACE,previous=state)
    all_at_once=m.register(names,x,space=m.SPACE,origin=origin)
    np.testing.assert_array_equal(new.centers,all_at_once.centers)
    np.testing.assert_array_equal(new.radius,all_at_once.radius)
    np.testing.assert_array_equal(new.centers[:6],first.centers)
    assert (m.bounds(new.centers,new.radius)[:6]<=m.bounds(first.centers,first.radius)).all()
    with pytest.raises(ValueError):
        m.register(names[:1],x[:1],space=m.SPACE,previous=state)
    with pytest.raises(ValueError):
        m.register(names[6:],x[6:],space=m.SPACE,previous=state,origin=origin)


def test_scores_and_loo_radius_against_explicit_norm():
    x,origin=data()
    bank=m.register(list('abcdefgh'),x,space=m.SPACE,origin=origin)
    z=m.project(x[0],origin)
    true=[np.linalg.norm(row-m.unit(np.delete(z,i,axis=0).mean(0)))**2 for i,row in enumerate(z)]
    np.testing.assert_allclose(max(true),bank.radius[0])
    query=x[3,0]
    v=m.project(query,origin)
    d=np.linalg.norm(bank.centers.astype(float)-v,axis=1)**2
    score=bank.verify_one(query,space=m.SPACE)
    np.testing.assert_allclose(score['margin'],np.max(m.bounds(bank.centers,bank.radius)-d),atol=1e-10)
    paired,evidence=bank.scores(x[:,0])
    assert (paired[:,0]>=paired[:,1]).all()
    np.testing.assert_allclose(paired[:,1],evidence.max(1))
    assert score['accepted']==(paired[3,1]>=0)
