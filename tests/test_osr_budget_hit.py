import numpy as np
from experiments.osr import budget_hit as m


def test_probability_change_preserves_uninformative_controls():
    rng=np.random.default_rng(0)
    data=rng.normal(size=(120,6,15))
    p=np.repeat(np.arange(6),20)
    data[np.arange(len(data)),p,0]=1.e3
    terms,count=m.learn(data)
    assert count==len(data)
    raw=np.linspace(-2.,2.,len(data))
    z,prob=m.policy(terms,data,p,p,raw,raw+1.)
    assert np.all(np.isfinite(prob)) and np.all((prob>0)&(prob<1))
    assert np.array_equal(z[:,m.ARMS.index('field')],raw)
    assert np.array_equal(z[:,m.ARMS.index('signature')],raw+1.)
    np.testing.assert_allclose(z[:,0],raw+np.log(prob[:,1]/prob[:,0]),rtol=1.e-10)


def test_individual_and_corridor():
    rng=np.random.default_rng(1)
    data=rng.normal(size=(160,8,15))
    terms,_=m.learn(data)
    p=data[:,:,0].argmax(1)
    a=data[:,:,1].argmax(1)
    v=rng.normal(size=len(data))
    scores,prob=m.policy(terms,data,p,a,v,v)
    one=m.policy(terms,data[:1],p[:1],a[:1],v[:1],v[:1])
    np.testing.assert_allclose(scores[:1],one[0],atol=1.e-10)
    np.testing.assert_allclose(prob[:1],one[1],atol=1.e-10)
    assert np.all(scores[:,m.ARMS.index('raw_hit')]<=v)
