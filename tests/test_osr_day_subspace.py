import numpy as np
import pytest

from experiments.osr import axis_transfer, day_subspace as d
from experiments.osr.score import methods


def test_day_variance_subtracts_packet_mean_noise_once():
    rng = np.random.default_rng(83)
    n = 13
    a = rng.normal(size=(n,n))
    w = a @ a.T/n
    b = rng.normal(size=(n,3))
    day = b@b.T/3
    # A 24-record mean contains W/24. The legacy statistic retains that contribution.
    total = (23/24)*w + (day + w/24)
    def factor(c):
        return np.linalg.inv(np.linalg.cholesky(np.eye(n)+n*c/np.trace(c))).T
    maps = np.stack((factor(w),factor(total))).astype('f')
    v,r = d.modes(maps,[np.trace(w),np.trace(total)])
    assert len(r)==3
    np.testing.assert_allclose((v.T*r)@v,day/(np.trace(w)/n),atol=4e-6)
    v,r = d.modes(maps[[0,0]],[np.trace(w)]*2)
    assert len(r)==0


def test_shared_day_and_noise_independent_support_sizes():
    axes = np.zeros((d.RANK,d.TOTAL),'f')
    r = np.zeros((16,d.RANK),'f')
    axes[0,0],r[0,0]=1,2
    p = dict(axes=axes,strength=r)
    for k in [1,4,5,1000]:
        v,g,_ = d.mapping(p,k,False)[8]
        metric = np.eye(320)+(v.T*g)@v
        assert metric[0,0]==pytest.approx(np.sqrt((1+1/k)/(1+1/k+4)))
        assert metric[1,1]==1
    assert d.mapping(p,5,True)[8][1][0]==-1


def test_no_source_replay_and_prefix_control(tmp_path):
    rng=np.random.default_rng(51)
    names,ids=tuple('abcdefg'),tuple(map(str,range(35)))
    x=rng.normal(size=(7,5,55,320)).astype('f')*.02
    for j,width in d.w.VIEWS:
        x[:,:,j,width:] = 0.
    table=rng.normal(size=(4,139))*.01
    axes=np.zeros((d.RANK,d.TOTAL),'f')
    axes[0,:5]=1/np.sqrt(5.)
    strength=np.zeros((16,d.RANK),'f')
    strength[0,0]=1.
    params=dict(table=table,axes=axes,strength=strength)
    reg=d.Membership.register
    a=reg(names[:6],ids[:30],x[:6],params=params,space=d.SPACE)
    b=reg(names[6:],ids[30:],x[6:],previous=a,space=d.SPACE)
    b.save(tmp_path/'state.npz')
    loaded=d.Membership.load(tmp_path/'state.npz')
    for name in params:
        np.testing.assert_array_equal(loaded.gate.params[name],params[name])
    q=x[:2,0].copy()
    s,h=loaded.scores(q,space=d.SPACE)
    prior=a.scores(q,space=d.SPACE)[1]
    np.testing.assert_allclose(h.reshape(2,4,7)[:,:,:6],prior.reshape(2,4,6),atol=1e-9)
    raw=axis_transfer.AxisTransfer.predict(q,x,params)
    np.testing.assert_allclose(h.reshape(2,4,7)[:,:2],raw[[0,2]].transpose(1,0,2),atol=1e-9)
    assert methods({'verifier':'day_subspace'})==(d.ARMS,d.PRIMARY)
    assert loaded.verify_one(q[0],space=d.SPACE)['margin']==pytest.approx(s[0,7])
    with pytest.raises(ValueError):
        reg(names[6:],ids[30:],x[6:],previous=a,params=params,space=d.SPACE)
    with pytest.raises(ValueError):
        d.check(dict(axes=axes,strength=-strength))
