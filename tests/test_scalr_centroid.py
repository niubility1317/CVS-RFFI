import numpy as np
import pytest
from experiments.pamf_phase2_practical.milkr import scalr_centroid as m
from experiments.pamf_phase2_practical import scalr_stability_pilot as runner
from tests.test_scalr_incremental import data, take


def test_centroid_energy_and_woodbury_against_primal():
    rng=np.random.default_rng(23)
    X=rng.normal(size=(20,14))
    Z=rng.normal(size=(7,14))
    y=np.repeat(np.arange(4),5)
    params,audit=m.coefficients(X@X.T,y)
    mean=X.reshape(4,5,-1).mean(1)
    noise=X-mean[y]
    scale=np.sum(noise**2)/16
    W=np.linalg.inv(np.eye(14)+noise.T@noise/scale)
    for name,op in [('prototype',np.eye(14)),('whiten',W)]:
        contrast=mean-mean.mean(0)
        norm=2*np.sum(contrast*(contrast@op))/3
        a,b=params[name]
        expected=2*Z@op@mean.T-np.sum(mean*(mean@op),1)
        np.testing.assert_allclose(Z@X.T@a+b,expected/norm,atol=1e-10)
        a,b=params['debias' if name=='prototype' else 'whiten_debias']
        corrected=[]
        for group in X.reshape(4,5,-1):
            K=group@op@group.T
            corrected.append((K.sum()-K.trace())/20)
        np.testing.assert_allclose(-b*norm,corrected,atol=1e-10)
    assert np.all(np.asarray(audit['keep'])<=1.)
    with pytest.raises(ValueError,match='two physical'):
        m.coefficients(np.eye(4),np.arange(4))


def test_incremental_fusion_and_query_independence():
    f,y,ids,rule=data(5)
    def args(i):
        return take(f,i),None,f['teacher_probs'][i],y[i],ids[i],rule
    b=m.fit(*args(y<6))
    c=m.fit(*args(y>=6),b,b)
    q=take(f,[1,4,11])
    plain=c.head.evaluate(q)
    np.testing.assert_allclose(plain['reference'],c.source.evaluate(q)[0][0],atol=1e-10)
    outputs=c.evaluate(q,None,None)
    assert set(outputs)==set(m.arms(5,4))
    assert 0<=c.weights.sum()<=1+1e-12
    single=c.evaluate(take(q,[1]),None,None)
    for key in outputs:
        np.testing.assert_allclose(outputs[key][1],single[key][0],atol=1e-10)
        np.testing.assert_allclose(outputs[key].sum(1),1.,atol=1e-10)
    cfg=runner.read(runner.CENTROID)
    assert sum(len(runner.suite.expected(runner.local(cfg,p),rx)) for p,rx in runner.units(cfg))==252
