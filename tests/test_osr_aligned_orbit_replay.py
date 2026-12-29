import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn
from experiments.osr import orbit_replay as m
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.t1=nn.Identity()
        self.pa_b2=nn.Identity()

    def forward(self,x):
        self.t1(x[:,:1,:64].expand(-1,72,-1))
        self.pa_b2(x[:,1:,:64].expand(-1,64,-1))
        return dict(t_emb=x[:,0,:160],f_emb=x[:,1,:160],pa_local=x[:,0,-160:])


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.core=SimpleNamespace(id_backbone=Body())
        self.sequence_pool=SimpleNamespace(output_projection=nn.Identity())

    def features(self,x):
        self.core.id_backbone(x)
        self.sequence_pool.output_projection(x.flatten(1)[:,:336])
        return x[:,1,-160:]

    def classify_features(self,z):
        return z[:,:6]


def test_eager_graph_body_matches_official_feature_collection():
    reader=Model().eval()
    x=np.random.default_rng(237).normal(size=(3,2,256)).astype("f")
    with torch.inference_mode():
        output=m.forward(reader,torch.from_numpy(m.phases(x)))
    fast,extra=m.decode(x,*[q.numpy() for q in output])
    expected,old=m.six.encode(reader,x,"cpu",64)
    assert fast.keys()==expected.keys()
    for k,v in fast.items():
        np.testing.assert_array_equal(v,expected[k])
    np.testing.assert_array_equal(extra,old)
    assert not reader.core.id_backbone._forward_hooks
    assert not reader.sequence_pool.output_projection._forward_pre_hooks


def test_reject_bad_deployment_shape_and_unusable_replay():
    x=np.zeros((2,2,256),dtype="f")
    with pytest.raises(ValueError):
        m.Encoder()(Model(),x,"cpu",64)
    with pytest.raises(ValueError):
        m.compare((x,x,x,{"z":x}),(x,x,x,{"z":x+.01}))
    with pytest.raises(ValueError):
        m.decode(x,np.zeros((8,2,4)),x)
    c=json.loads(Path("configs/osr_aligned_237.json").read_text())
    check_config(c)
    assert c["orbit_runtime"]==m.ENGINE and scheme(c).PRIMARY=="locked_history_paired"
