import numpy as np
import pytest

from experiments.osr import budget_oob as oob


def test_authorized_old_library_and_exact_block_exclusion(tmp_path):
    rng=np.random.default_rng(8)
    table=[]
    old=0
    for n,sid in ((6,'s'),(8,'t')):
        ids=tuple(map(str,range(n*20)))
        table.append((n,sid,tuple(map(str,range(n))),ids))
        for b in range(4):
            probe=oob.block_rows(ids,b)
            assert not np.intersect1d(probe,oob.blocks.block_ids(n,b)).size
            known=np.zeros((len(probe),n,2))
            known[:,:,0]=b
            known[:,:,1]=rng.normal(size=(len(probe),n))
            arrival=rng.normal(size=((n-old)*15 if old else 0,old,2))
            np.savez(tmp_path/f'oob-{b}-{n}.npz',known=known,novel=arrival,sid=sid,ids=np.array(ids)[probe])
        x,y=oob.merge(tmp_path,n,sid,ids,old)
        assert x.shape==(n*20,n,3,2)
        assert np.all(x[:,0,:,0]!=(np.arange(n*20)%20//5)[:,None])
        if old:
            assert y.shape==(40,6,3,2)
        old=n
    oob.fit_states(tmp_path,table)
    with pytest.raises(ValueError):
        oob.Detector.load(tmp_path/'osr-8.npz',table[1][2],ids[::-1])
    m=oob.Detector.load(tmp_path/'osr-8.npz',table[1][2],ids)
    data=rng.normal(size=(5,8,4,2))
    p=np.arange(5)
    a=p[::-1]
    mean=data.sum(3).mean(2)
    old=mean[p,p]
    z=np.zeros(len(p))
    out=m.score(data,p,a,old,z)[0]
    assert np.allclose(out[:1],m.score(data[:1],p[:1],a[:1],old[:1],z[:1])[0])
    assert np.allclose(out[:,0]-out[:,-1],old-mean[p,a])
    with pytest.raises(ValueError):
        m.score(data,p,a,old+1,z)
