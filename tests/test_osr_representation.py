import numpy as np
import torch
import pytest

from experiments.osr.channel_repr import Encoder,Representation,loss,ARMS


def test_phase_scale_invariance_and_valid_gradients():
    torch.manual_seed(17)
    net = Encoder()
    x = torch.randn(12,2,256)
    rotated = 3*torch.stack((-x[:,1],x[:,0]),1)
    torch.testing.assert_close(net(x),net(rotated),atol=2e-6,rtol=2e-5)
    torch.testing.assert_close(net(x)[:1],net(x[:1]),atol=2e-6,rtol=2e-5)
    terms = loss(net(x),torch.arange(6).repeat(2))
    sum(terms).backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())


def test_last_snapshot_matches_standalone_without_query_replay(tmp_path):
    rng = np.random.default_rng(83)
    x = rng.normal(size=(11,5,18,320))
    q = rng.normal(size=(6,18,320))
    init = Representation.register(x[:6])
    state = Representation.register(x[6:],init)
    state.save(tmp_path/'v.npz')
    loaded = Representation.load(tmp_path/'v.npz')
    scores,_ = loaded.scores(q)
    assert loaded.verify_one(q[3],6)['margin']==pytest.approx(scores[3,ARMS.index('joint_guard')])
    assert np.all(scores[:,ARMS.index('joint_guard')]<=scores[:,ARMS.index('joint_mix')])
    assert np.all(scores[:,ARMS.index('joint_keep')]>=init.scores(q)[0][:,-1]-1e-8)
