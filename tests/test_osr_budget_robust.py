import numpy as np
import pytest
from scipy.optimize import check_grad
from experiments.osr import budget_robust as module


@pytest.mark.parametrize('robust',[False,True])
def test_stratified_auc_gradient(robust):
    rng=np.random.default_rng(12)
    beta=.2*rng.normal(size=11)
    x=rng.normal(size=(78,10))
    groups=np.array_split(rng.permutation(39),3)
    def at(u):return module.objective(u,x,groups,robust)
    assert check_grad(lambda u:at(u)[0],lambda u:at(u)[1],beta)<1.e-5


def test_quality_invariant_to_constant_rotation_and_gain():
    rng=np.random.default_rng(19)
    x=rng.normal(size=(4,2,256))
    assert np.allclose(module.quality(x),module.quality(3*x[:,::-1]*np.array([-1.,1.])[None,:,None]))
    assert np.allclose(module.quality(x[:1]),module.quality(x)[:1])


def test_independent_nominations():
    x=np.zeros((4,4))
    p=np.arange(4)
    a=3-p
    m=np.eye(4)
    v=np.zeros(4)
    s=module.Detector.scores(x,p,a,m,v,v)
    assert np.all(s[:,0]==1) and np.all(s[:,-1]==0)
    with pytest.raises(ValueError):
        module.Detector.scores(x,p,-a,m,v,v)
