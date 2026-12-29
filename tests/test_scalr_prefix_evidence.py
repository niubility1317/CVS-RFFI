import json
from pathlib import Path
import pytest
import numpy as np

from experiments.pamf_phase2_practical import scalr_corroborate_run as run
from experiments.pamf_phase2_practical.milkr import scalr_prefix_evidence as m


def test_soft_challenge_requires_current_evidence_and_previous_winner():
    s=np.zeros((6,16))
    s[:,1]=1.9
    s[:,12]=2.
    s[1:4,8]=1.95
    s[4,1]=2.1
    s[5,1]=1.6
    sub=np.zeros_like(s)
    sub[:,1]=1.
    sub[2,12]=2.
    z=np.zeros_like(s)
    z[:,8]=1.
    z[3,12]=2.
    cases=m.review_cases(s,sub,z,z,11)
    first=np.array([1,1,1,3,1,1])
    past=np.array([0,8,0,8,8,8])
    result=m.restore(s,cases,first,past)
    assert list(result.argmax(1))==[1,8,12,12,1,12]
    assert not np.shares_memory(result,s)
    assert list(m.restore(s,cases,first,past,width=0.).argmax(1))==[1,1,12,12,1,12]
    with pytest.raises(ValueError):
        m.review_cases(s,sub,z,z,0)


def test_only_eligible_packets_and_direct_never_takes_restored_values(monkeypatch):
    class Pair:
        raw='raw'
        restored='pagr'
    calls=[]
    def score(bank,x,length,mask):
        calls.append((bank,x['pos'][mask].tolist(),length))
        return x['evidence'][mask]
    monkeypatch.setattr(m,'earlier_scores',score)
    raw=dict(pos=np.arange(4),evidence=np.array([[1.,2.,3.],[1.,4.,1.],[4.,1.,3.],[3.,1.,0.]]))
    other=dict(pos=np.arange(4),evidence=np.array([[3.,2.,1.],[3.,4.,1.],[1.,4.,5.],[1.,0.,5.]]))
    x,y=np.array([0,1,0,1],bool),np.array([1,0,0,1],bool)
    p,v=m.decisions(Pair,raw,other,-1,x,y)
    assert calls==[('raw',[0,1,3],-1),('pagr',[1,3],-1)]
    assert p[1]==1 and p[0]==p[2]==-1
    assert v.tolist()==[2,1,-1,0]
    calls.clear()
    m.decisions(Pair,raw,other,1,np.zeros_like(x),np.zeros_like(x))
    assert not calls


def test_configuration_requires_the_original_chronology():
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_prefix_evidence_20261230.json').read_text())
    run.check(cfg)
    for k in ('units','gate','memory_source','solver','sessions'):
        with pytest.raises(ValueError):
            run.check(dict(cfg,**{k:'other'}))
