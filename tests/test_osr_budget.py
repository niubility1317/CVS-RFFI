"""Physical-role, open-set and packet-isolation regression checks for R244."""
from pathlib import Path
import pickle
import numpy as np
import pytest
from experiments.pamf_phase2_practical.io import read
from experiments.osr.budget_interface import check,original
from experiments.osr.budget_density import Detector
from experiments.osr.target_exclusion import target_references
from experiments.osr.score import metrics


def test_two_day_registration_cannot_use_future_queries_or_the_single_day_id():
    cfg=read('configs/osr_budget_246.json')
    check(cfg)
    for row in (dict(cfg,dates=['2021_03_08','2021_03_23']),
                dict(cfg,dates=['2021_03_01','2021_03_08']),
                dict(cfg,capsule=read('configs/osr_budget_244.json')['capsule'])):
        with pytest.raises(ValueError):
            check(row)


@pytest.mark.parametrize('field,value',[('shots',5),('receiver','1-1'),('classifier','R88'),
    ('stages',[6,11,16,26]),('paths',['clean']),('seed',2026092702),('build_support',False)])
def test_prohibit_mismatched_roles(field,value):
    cfg=read('configs/osr_budget_244.json')
    check(cfg)
    with pytest.raises(ValueError):
        check(dict(cfg,**{field:value}))


def test_read_payload_for_target_only(tmp_path,monkeypatch):
    x=np.arange(1024,dtype=float).reshape(2,256,2)
    # Data nesting TX / receiver / day / equalization setting.
    data=dict(rx_list=['1-1','1-20'],tx_list=['a'],capture_date_list=['2021_03_08'],
              equalized_list=[0,1],data=[[[[x+1,x+2]],[[x+3,x]]]])
    for leaf in ['ManySig','ManyTx','ManyRx','SingleDay']:
        (tmp_path/(leaf+'.pkl')).write_bytes(pickle.dumps(data,protocol=3))
    with pytest.raises(ValueError):
        target_references(tmp_path,['a'],'1-1','2021_03_08')
    with pytest.raises(ValueError):
        target_references(tmp_path,['a'],'1-20','2021_03_15')
    calls=[]
    old=Path.open
    def record(path,*a,**kw):
        f=old(path,*a,**kw)
        read=f.read
        def logged(size):
            b=read(size)
            if size>=4096:
                calls.append(b)
            return b
        f.read=logged
        return f
    monkeypatch.setattr(Path,'open',record)
    got=target_references(tmp_path,['a'],'1-20','2021_03_08')
    assert np.array_equal(got['a'],np.concatenate([x]*4))
    assert calls==[x.tobytes()]*4


def test_per_sample_invariance_and_bank_reload(tmp_path):
    rng=np.random.default_rng(19)
    y=np.repeat(np.arange(6),20)
    def unit(x):
        return x/np.linalg.norm(x,axis=-1,keepdims=True)
    prototypes=rng.normal(size=(6,7,16))
    a=unit(prototypes[y]+rng.normal(size=(len(y),7,16)))
    x=unit(rng.normal(size=(len(y),256))+1j*rng.normal(size=(len(y),256)))
    v=(x,a,a)
    ids=tuple(map(str,range(len(y))))
    names=tuple('abcdef')
    d=Detector.fit(names,ids,v,'space')
    file=tmp_path/'state.npz'
    d.save(file)
    with pytest.raises(ValueError):
        Detector.load(file,names,ids[::-1],v,'space')
    with pytest.raises(ValueError):
        Detector.fit(names,ids[:-1]+ids[:1],v,'space')
    new=Detector.load(file,names,ids,v,'space')
    sample=tuple(arr[:3] for arr in v)
    proposals=rng.normal(size=(3,6))
    scores=d.score(sample,proposals,space='space')[0]
    single=new.score(tuple(t[:1] for t in sample),proposals[:1],space='space')[0]
    assert np.allclose(scores[0],single[0])
    assert np.array_equal(scores[:,0],scores[:,-1])
    with pytest.raises(ValueError):
        d.score(sample,proposals,space='mismatch')


def test_wrong_known_is_still_known_and_ties_are_half():
    y=np.array([0,1,1,2,3])
    wrong=np.array([1,0,0,0,0])
    m=metrics(y,2,wrong,np.array([1.,0.,0.,0.,0.]),[],0,None,2)
    assert m['auc']==pytest.approx(.75) and m['A']==0
