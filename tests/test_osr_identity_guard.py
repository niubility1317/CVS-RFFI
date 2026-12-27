import numpy as np
import pytest

from experiments.osr import identity_guard as g
from experiments.osr.score import methods


def test_nearest_symmetric_correction_fixes_contrasts():
    rng = np.random.default_rng(26052)
    c = rng.normal(size=(6,13))
    c[4] = c[1]  # allow rank deficiency
    v = np.linalg.qr(rng.normal(size=(13,7)))[0].T
    gain = rng.uniform(.1,.9,7)
    projected = g.residual_axes(c,v)
    p = np.eye(13)-np.linalg.pinv(c[1:]-c[0])@(c[1:]-c[0])
    a = np.eye(13)-(projected.T*gain)@projected
    np.testing.assert_allclose(a,np.eye(13)-p@(v.T*gain)@v@p,atol=1e-11)
    np.testing.assert_allclose((c-c.mean(0))@a,c-c.mean(0),atol=1e-11)
    np.testing.assert_allclose(g.residual_axes(c[::-1]+5,v),projected,atol=1e-11)
    assert np.all(np.linalg.eigvalsh(a)>.099)
    np.testing.assert_allclose(g.residual_axes(np.zeros_like(c),v),v)


def test_summary_contract_excludes_packet_payloads(tmp_path):
    v = dict(space=g.SPACE,seed=2026092701,axes=np.zeros((48,4288)),strength=np.zeros((16,48)))
    np.savez(tmp_path/'bad.npz',**v,records=np.zeros(1))
    with pytest.raises(ValueError):
        g.summary(tmp_path/'bad.npz',2026092701)
    np.savez(tmp_path/'good.npz',**v)
    with pytest.raises(ValueError):
        g.summary(tmp_path/'good.npz',2026092702)
    assert set(g.summary(tmp_path/'good.npz',2026092701))=={'axes','strength'}


def test_changed_geometry_but_same_controls_after_registration(tmp_path):
    rng=np.random.default_rng(52)
    x=rng.normal(size=(8,5,55,320)).astype('f')*.02
    for j,width in g.w.VIEWS:
        x[:,:,j,width:] = 0.
    axes=np.zeros((48,4288),'f')
    axes[:8,:8]=np.eye(8)
    strength=np.zeros((16,48),'f')
    strength[0,:8]=1.
    params=dict(table=rng.normal(size=(4,139))*.01,axes=axes,strength=strength)
    names,ids=tuple('abcdefgh'),tuple(map(str,range(40)))
    def enroll(cls):
        a=cls.register(names[:6],ids[:30],x[:6],params=params,space=g.SPACE)
        return cls.register(names[6:],ids[30:],x[6:],previous=a,space=g.SPACE)
    b=enroll(g.Membership)
    b.save(tmp_path/'state.npz')
    b=g.Membership.load(tmp_path/'state.npz')
    control=enroll(g.day.Membership)
    q=x[:3,0]
    s,h=b.scores(q,space=g.SPACE)
    ref=control.scores(q,space=g.SPACE)[0]
    np.testing.assert_allclose(s[:,:6],ref[:,[0,1,2,3,6,7]],atol=1e-10)
    assert methods({'verifier':'identity_guard'})==(g.ARMS,g.PRIMARY)
    assert not np.allclose(h[:,16:24],h[:,24:])
    assert b.verify_one(q[0],space=g.SPACE)['margin']==pytest.approx(s[0,7])
    with pytest.raises(ValueError):
        g.day.Membership.load(tmp_path/'state.npz')
