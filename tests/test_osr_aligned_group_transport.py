import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_group_transport as runner,group_transport_verifier as m
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_transport_preserves_average_and_winner_fraction():
    r=np.random.default_rng(242)
    for old,n,size in ((6,11,5),(11,16,5),(16,26,10),(6,26,10)):
        v=m.arrival(r.normal(size=(25,old,6)),r.integers(0,old,25))
        t=np.exp(m.expected(v,n,size))
        selected=t[:,2]
        rest=(t[:,0]*size-selected)/(size-1.)
        np.testing.assert_allclose((selected+(n-1)*rest)/n,np.exp(v[:,2]),atol=1.e-9)
        np.testing.assert_allclose(selected/(n*np.exp(v[:,2])),np.exp(v[:,0]-v[:,2])/old,atol=1.e-9)
        np.testing.assert_allclose(m.expected(v,old,min(size,old))[:,0],
                                   m.expected(v,old,min(size,old))[:,1],atol=1.e-9)
        assert (t[:,3]<=1.+1.e-10).all()


def test_no_update_of_older_names_and_single_reconstruction():
    r=np.random.default_rng(33)
    histories=[]
    previous=None
    for n in m.BIRTH:
        x=r.normal(size=(9,n,6))
        ref=m.normalizer(histories)
        t,current=m.step(x,ref,previous)
        if previous is not None:
            np.testing.assert_array_equal(t[:,:previous.shape[1]],previous)
        old=0 if previous is None else previous.shape[1]
        ctrl=m.prior.part(x,ref[:,:4],old,n)
        np.testing.assert_allclose(t[:,old:,1],ctrl[:,:,0],atol=1.e-11)
        np.testing.assert_allclose(t[:,old:,4:6],ctrl[:,:,4:6],atol=1.e-11)
        base=r.normal(size=(len(x),n))
        scores=m.fuse(base,t,current)
        a=m.verify_one(base[-1,-1],x[-1],ref,name=n-1,names=list(range(n)),registered_at=n)
        assert a["margin"]==pytest.approx(scores[-1,-1,0])
        if n<26:
            k=50 if n==16 else 25
            histories.append(m.arrival(r.normal(size=(k,n,6)),r.integers(0,n,k)))
        previous=t
    cfg=json.loads(Path("configs/osr_aligned_242.json").read_text())
    check_config(cfg)
    assert scheme(cfg) is runner
    with pytest.raises(ValueError):
        m.step(x,ref[:-1],None)
