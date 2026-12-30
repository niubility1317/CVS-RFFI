import numpy as np
import torch
from experiments.osr import budget_quality_pairs as m


def test_symmetric_quality_and_opposite_references():
    rng=np.random.default_rng(21)
    x,y=rng.normal(size=(2,36))
    np.testing.assert_array_equal(m.coordinates(x,y),m.coordinates(y,x))
    left=m.halves(np.arange(120))
    assert left.shape==(120,6,10)
    np.testing.assert_array_equal(left[0,1],np.arange(30,40))
    np.testing.assert_array_equal(left[16,2],np.arange(40,50))


def test_score_does_not_use_other_probes_or_quality_intercept():
    rng=np.random.default_rng(10)
    x=rng.normal(size=(120,6,10,20))
    error=np.exp(rng.normal(size=len(x)))
    model=m.Contrast.fit(x,error)
    where=m.halves(error)
    score=model.compare(x,error,where)
    np.testing.assert_allclose(score[:1],model.compare(x[:1],error[:1],where[:1]),atol=1.e-8)
    neutral=m.Contrast(model.location,model.scale,model.qref,model.mid,model.offset,model.slope,
                       np.zeros_like(model.direction))
    assert not np.any(neutral.compare(x,error,where)[:,:,:,1])


def test_calibrated_score_and_unchanged_prior():
    torch.set_num_threads(1)
    rng=np.random.default_rng(1)
    net=m.network.Member(m.network.OpenList().eval().requires_grad_(False),np.zeros(20),np.ones(20))
    terms=rng.normal(size=(120,6,15))
    tensors=rng.normal(size=(120,6,10,20))
    models,weights,alpha,info=m.calibrate(terms,tensors,rng.uniform(size=120),[net]*3)
    assert 0.<=alpha<=1 and np.all(np.array(info['brier_live'])<=np.array(info['brier_fixed'])+1.e-8)
    def sensors(k):
        s=rng.normal(size=(k,2,256))
        return (s[:,0]+1j*s[:,1],rng.normal(size=(k,7,32)),rng.normal(size=(k,7,32))),m.network.field.measure(s),tuple(rng.normal(size=(k,4)) for _ in range(4))
    ref=(*sensors(120),[net]*3,models,weights,alpha)
    controls=rng.normal(size=(6,4))
    z=m.decisions(ref,*sensors(4),rng.normal(size=(4,6,4,2)),rng.normal(size=(4,6,2)),
                  np.arange(4),np.arange(4),*controls)
    np.testing.assert_array_equal(z[:,m.ARMS.index('prior')],controls[-2])
    np.testing.assert_array_equal(z[:,m.ARMS.index('field')],controls[2])
