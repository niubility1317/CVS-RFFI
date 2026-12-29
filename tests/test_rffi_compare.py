"""Protocol and numerical checks independent of the evaluation panel."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.osr.rffi_compare import check_query, load_model
from experiments.osr.rffi_models import cpar_calibrate, fit_cpar, fit_jr
from experiments.osr.rffi_score import aligned, auc_cells
from experiments.osr.aligned_predict import check_config

CFG = json.loads((Path(__file__).parents[1]/'configs/rffi_compare.json').read_text())


def test_roles_and_alignment():
    check_config(CFG)
    for key,value in [('shots',4),('paired_clean',True),('classifier_ref','old'),('splits',['stale'])]:
        with pytest.raises(ValueError):
            check_config(dict(CFG,**{key:value}))
    q = dict(ids=np.arange(1728),iq=np.zeros((1728,2,256)))
    with pytest.raises(ValueError):
        check_query(dict(q,y=np.zeros(1728)),[])
    with pytest.raises(ValueError):
        check_query(q,[1727])
    with pytest.raises(ValueError):
        aligned(dict(q,names=np.array(['a']),split='s'),q['ids'][::-1],['a'],'s')


def test_loso_and_minimum_scale():
    # One anomalous shot has four identical remaining shots in its class.
    weak = torch.tensor([1.,0.]).expand(2,5,8,2).clone()
    weak[1] *= -1
    weak[0,0] = torch.tensor([0.,1.])
    _,scale,tau = cpar_calibrate(weak,weak.clone(),dict(CFG['cpar'],quantile=1.))
    assert torch.all(scale>0)
    assert tau.item()==pytest.approx(1e6)


@pytest.mark.parametrize('key,fit',[('cpar',fit_cpar),('jr',fit_jr)])
def test_single_query_and_batch_agree(key,fit):
    torch.manual_seed(123)
    torch.set_num_threads(2)
    state = fit(torch.randn(10,2,256),2,dict(CFG[key],steps=1),torch.randn(10,6,2,256),.68)
    assert sum(state['sat_exposure'])==(10 if key=='cpar' else 32)
    with torch.inference_mode():
        infer = load_model(state,2,key,'cpu')
        x = torch.randn(4,2,256)
        one, many = infer(x[:1]), infer(x)
        assert torch.equal(one[0],many[0][:1])
        torch.testing.assert_close(one[1],many[1][:1],atol=2e-4,rtol=2e-4)


def test_device_pair_orientation_and_ties():
    y = np.repeat(np.arange(36),48)
    s = (y<26).astype(float)
    s[y==0] = 0.
    expected = np.ones((26,10))
    expected[0] = .5
    np.testing.assert_array_equal(auc_cells(y,26,s),expected)


def test_recovery_rejects_missing_stage_and_no_satellite():
    from experiments.osr.rffi_recover import verify_inventory
    rows = []
    for n,sid in zip(CFG['stages'],CFG['splits']):
        for tag in ['cpar','jr']:
            count = 800*(n*5 if tag=='cpar' else 32)
            rows.append(dict(classes=n,split=sid,method=tag,sat_exposure=[1]*5+[count-5]))
    verify_inventory(CFG,rows)
    with pytest.raises(ValueError,match='Incomplete'):
        verify_inventory(CFG,rows[:-1])
    rows[0]['sat_exposure'][0] = 0
    with pytest.raises(ValueError,match='satellite'):
        verify_inventory(CFG,rows)


def test_no_native_torch_numpy_export(monkeypatch):
    from experiments.osr.rffi_compare import export_prediction
    def unavailable(*args,**kwargs):
        raise RuntimeError("native export unavailable on N607")
    monkeypatch.setattr(torch.Tensor,'numpy',unavailable)
    y,s = export_prediction(torch.tensor([1,0]), torch.tensor([[-1.,0.],[2.,-3.]]))
    np.testing.assert_array_equal(y,[1,0])
    np.testing.assert_array_equal(s,[[-1.,0.],[2.,-3.]])
    assert y.dtype==np.int64 and s.dtype==np.float32
