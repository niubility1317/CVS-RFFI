import numpy as np

from experiments.osr import axis_transfer as m


def test_transfer_shrinkage_and_common_shift():
    rng = np.random.default_rng(47)
    panel = rng.normal(size=(5,5,16,3))
    panel[:,:,:,0] = np.arange(5)[:,None,None]
    panel[:,:,:,1] = np.arange(5)[None,:,None]
    mean, w = m.estimate(panel)
    assert np.all((w[:,0]>.5)&(w[:,1]<.5))
    q, centers = panel[0], panel.mean(1)
    a = m.similarity(q, centers, panel)
    np.testing.assert_allclose(a, m.similarity(q+5,centers+5,panel+5), atol=1e-12)
    for shift,weight in ((0,np.ones_like(w)),(12,w)):
        x,y = (q[2]-mean)*np.sqrt(weight),(centers[3]-mean)*np.sqrt(weight)
        cos = (x*y).sum(1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1))
        np.testing.assert_allclose(a[2,3,shift:shift+6], [*cos[:5],cos[5:8].mean()])


def test_initial_panel_history_and_exclusion():
    rng = np.random.default_rng(47)
    bank = rng.normal(size=(8,5,55,320))
    q = bank[:2,1].copy()
    a = m.features(q,bank)
    np.testing.assert_allclose(a[:,:6],m.features(q,bank[:6]),atol=1e-12)
    # Moving the two fresh devices cannot change results of the original six.
    bank[6:] += 5
    np.testing.assert_allclose(a[:,:6],m.features(q,bank)[:,:6],atol=1e-12)
    b = bank[:,:,m.NATIVE]
    np.testing.assert_allclose(a[:,1:2],m.similarity(q[:,m.NATIVE],b[1:2].mean(1),
                               b[[0,2,3,4,5]]),atol=1e-12)
