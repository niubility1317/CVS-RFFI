import numpy as np
import pytest

from experiments.osr import orbit_kernel as g
from experiments.osr import axis_transfer
from experiments.osr.score import methods


def complex_modes(x):
    f = g.harmonic(x)
    return f[:,:,0]+1j*f[:,:,1]


def test_harmonics_are_cyclic_and_tensor_identity():
    rng = np.random.default_rng(54)
    x = rng.normal(size=(8,6,7))
    v = complex_modes(x)
    a = np.stack((v[:1],v[:1]),axis=1)
    b = np.stack((v[1:],v[1:]),axis=1)[None]
    k = g.kernels(a,b)
    def tensor(z):
        return np.kron(np.kron(z[0],z[0]),z[1].conj())
    ref = np.mean([np.vdot(tensor(v[0]),tensor(z)).real for z in v[1:]])
    assert k[1,0,0]==pytest.approx(ref,abs=1e-6)
    for shift in range(1,8):
        u = complex_modes(np.roll(x,shift,axis=0))
        np.testing.assert_allclose(g.kernels(np.stack((u[:1],u[:1]),axis=1),b),k,atol=1e-6)
    assert not g.harmonic(np.ones_like(x)).any()
    with pytest.raises(ValueError):
        g.harmonic(x[:-1])


def test_unchanged_base_and_serialized_controls(tmp_path):
    rng=np.random.default_rng(72)
    def fake_encoder(iq, recovered):
        phases=[{k:rng.normal(size=(len(iq),d)).astype('f') for k,d in zip(
            ('z_id','fft','t_emb','f_emb','pa_local','sig_views'),(160,96,160,160,160,336))} for _ in range(8)]
        f=g.aggregate(phases)
        extra=f.pop('harmonics')
        for k,v in g.phase_orbit.ensemble_moments(phases).items():
            np.testing.assert_array_equal(f[k],v)
        assert extra.shape==(len(iq),2,2,g.WIDTH)
        return f,f,extra
    a,b=rng.normal(size=(2,40,2,256)).astype('f')
    x=g.extract(a,b,fake_encoder).reshape(8,5,g.DEPTH,320)
    ids=tuple(map(str,range(40)))
    p=dict(table=rng.normal(size=(4,139))*.01)
    def model(module,z):
        first=module.Membership.register(tuple('abcdef'),ids[:30],z[:6],params=p,space=module.SPACE)
        return module.Membership.register(('g','h'),ids[30:],z[6:],previous=first,space=module.SPACE)
    xold = x[:,:,:55]
    new = model(g,x)
    ref = model(axis_transfer,xold)
    q=x[:3,0]
    s,h=new.scores(q,space=g.SPACE)
    base = ref.scores(q[:,:55],space=axis_transfer.SPACE)[0]
    np.testing.assert_allclose(s[:,:4],base[:,[0,1,4,5]],atol=1e-9)
    assert methods({'verifier':'orbit_kernel'})==(g.ARMS,g.PRIMARY)
    assert np.max(h.reshape(3,4,8)[:,2:]-h.reshape(3,4,8)[:,1:2])<=np.log(2)
    assert [a.shape[1] for a in new.gate.prepared.null]==[25]*6+[30]*2
    new.save(tmp_path/'test.npz')
    bank=g.Membership.load(tmp_path/'test.npz')
    assert bank.verify_one(q[0],space=g.SPACE)['margin']==pytest.approx(s[0,-1])
    with pytest.raises(ValueError):
        bank.verify_one(q[0],space=axis_transfer.SPACE)
