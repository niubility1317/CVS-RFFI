import numpy as np
import pytest

from experiments.osr.verifier import Verifier, Geometry, unit, squared, RIDGE, ARMS
from experiments.osr.score import metrics, ranking, weights, verify_predictions
from experiments.osr.build import eligible
from experiments.osr.predict import take, check
from experiments.pamf_phase2_practical.io import read


def test_counterfactual_equals_literal_removal():
    rng = np.random.default_rng(94)
    x = unit(rng.normal(size=(6,5,16)))
    q = unit(rng.normal(size=(4,16)))
    g = Geometry(x)
    def variance(z):
        gram = np.exp(-squared(z,z)/g.band)
        k = np.exp(-squared(q,z)/g.band)
        return 1+RIDGE-(k*np.linalg.solve(gram+RIDGE*np.eye(len(z)),k.T).T).sum(1)
    v = variance(g.x)
    drop = variance(g.x[5:])
    single = np.max([variance(np.delete(g.x,i,axis=0)) for i in range(5)],axis=0)
    np.testing.assert_allclose(g.evaluate(q)['schur'][:,0],np.log(drop/v),atol=1e-12)
    np.testing.assert_allclose(g.evaluate(q)['robust'][:,0],np.log1p((drop-single)/v),atol=1e-12)


def test_registration_reload_and_independence(tmp_path):
    rng = np.random.default_rng(4)
    x = rng.normal(size=(11,5,32))
    first = Verifier.register(x[:6])
    before = first.verify_one(x[0,0],0)
    later = Verifier.register(x[6:],first)
    assert first.verify_one(x[0,0],0)==before and first.anchor==later.anchor
    later.save(tmp_path/'v.npz')
    loaded = Verifier.load(tmp_path/'v.npz')
    with pytest.raises(FileExistsError):
        loaded.save(tmp_path/'v.npz')
    q = rng.normal(size=(7,32))
    scores,_ = loaded.scores(q,np.arange(7))
    for i in range(7):
        assert loaded.verify_one(q[i],i)['margin']==pytest.approx(scores[i,ARMS.index('robust_local')])
    with pytest.raises(ValueError):
        first.verify_one(q[1],6)


def test_truth_last_macro_ties_and_missing(tmp_path):
    cfg = read('configs/osr_r01.json')
    with pytest.raises(FileNotFoundError,match='complete.json'):
        verify_predictions(tmp_path,cfg)
    y = np.array([0,0,0,1,2,2,3])
    p = np.array([0,0,0,0,0,1,1])
    s = np.ones(len(y))
    r = metrics(y,2,p,s,[3],0,None,3)
    assert r['A']==r['W']==.5 and r['C']==1 and r['R']==0
    assert r['oscr']==.25 and r['auc']==.5 and r['upper_R']==0
    r = metrics(y,4,p,s,[],0,None,4)
    assert r['R'] is None and r['H'] is None and r['auc'] is None
    w = weights(y,y<2)
    assert ranking((y<2)*1.,w,weights(y,y>=2),p==y)['upper_R']==1.


def test_forbidden_fields_physical_duplicates_and_overlap():
    cfg = read('configs/osr_r01.json')
    with pytest.raises(ValueError):
        check({'phase2_data_status':'VALIDATED_ONCE','query_y':[1]},cfg)
    z = np.zeros((4,256,2),dtype=np.float64)
    z[2]=1
    z[3]=2
    from experiments.pamf_phase2_practical.full_data import rows
    assert eligible(z,rows(z[2:3])).tolist()==[0,3]
    sid = cfg['splits'][0]
    d = dict(ids=np.arange(30),names=np.arange(6),iq=np.zeros((30,2,256)),y=np.repeat(np.arange(6),5),
             capsule_id=cfg['capsule'],split_id=sid)
    take(d,cfg,sid,0,6,[])
    for bad in (dict(d,truth=1),dict(d,split_id='wrong'),dict(d,ids=np.zeros(30))):
        with pytest.raises(ValueError):
            take(bad,cfg,sid,0,6,[])
    with pytest.raises(ValueError):
        take(d,cfg,sid,0,6,[3])


def test_compact_without_selected_receiver(tmp_path):
    import pickle
    from experiments.pamf_phase2_practical.full_data import legacy_reference
    sample = dict(tx_list=['tx'],rx_list=['different'],capture_date_list=['day'],equalized_list=[1])
    for name in ['ManySig','ManyTx','ManyRx','SingleDay']:
        (tmp_path/(name+'.pkl')).write_bytes(pickle.dumps(sample))
    assert legacy_reference(tmp_path,['tx'],['1-20','24-12'])==({}, {})
