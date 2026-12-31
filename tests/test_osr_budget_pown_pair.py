from pathlib import Path
import json
import pytest
import torch
from experiments.osr import budget_pown_pair as m


def test_pairing_is_not_a_replay_of_e50_states():
    for r in m.ROWS:
        c=json.loads(Path(f'configs/osr_budget_{r}.json').read_text())
        m.validate(c)
        for overrides in (dict(policy_run='stale'),dict(ground='wrong'),dict(ground_row='other'),
                          dict(open_fraction=.1),dict(seed=2026092702),dict(shots=5),
                          dict(dates=['2021_03_08','2021_03_01']),dict(classifier='R88')):
            with pytest.raises(ValueError):
                m.validate(dict(c,**overrides))


def test_illegal_tail_or_different_physical_contract_rejected(tmp_path):
    p=tmp_path/'source.json'
    p.write_text('{"split":"F0"}',encoding='utf-8')
    source=tmp_path/'e50'
    f=dict(row='pOwn54_e75',seed=1,base=m.SOURCE,epoch=75,updates=16650,
           parent_source=str(source),target_reads=0,U_truth_read=False)
    done=dict(config=dict(open_extension=f['row'],model_seed=1),source_contract=str(p),updates=5550,
              ancestors=[str(source)],status='SOURCE_FROZEN',target_access=False,U_truth_read=False,head_fit_updates=0)
    m.lineage(f,done,source,dict(split='F0'),1)
    for fr,d,split in ((dict(f,target_reads=1),done,'F0'),(f,dict(done,ancestors=['x']),'F0'),
                       (f,dict(done,U_truth_read=True),'F0'),(f,done,'F1')):
        with pytest.raises(ValueError):
            m.lineage(fr,d,source,dict(split=split),1)


class Reader(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.core=torch.nn.Module()
        self.core.id_backbone=torch.nn.Module()
        self.core.id_backbone.cls_head=torch.nn.Linear(160,6)
        self.response_projection=torch.nn.Linear(160,160)

    def features(self,x):
        return x+self.response_projection(x)

    def classify_features(self,z):
        return self.core.id_backbone.cls_head(z)


def test_orthogonal_readout_preserves_native_logits_and_independent_gradients():
    enc=Reader().eval().requires_grad_(False)
    wrapper=m.OpenReader(enc)
    x=torch.randn(4,160,requires_grad=True)
    native=enc.features(x)
    z=wrapper.features(x)
    torch.testing.assert_close(wrapper.classify_features(z),enc.classify_features(native))
    u=torch.nn.functional.normalize(native,dim=1)
    torch.testing.assert_close((z*u).sum(1),torch.full((4,),.99**.5))
    torch.testing.assert_close(z.norm(dim=1),torch.ones(4))
    torch.testing.assert_close((z-u*(.99**.5))@wrapper.q,torch.zeros(4,6),atol=1.e-6,rtol=0)
    g=torch.autograd.grad(z[0].sum(),x)[0]
    assert g[0].norm()>0 and torch.count_nonzero(g[1:])==0
    with torch.inference_mode():
        a=wrapper.features(x[:1])
        b=wrapper.features(x[1:])
        torch.testing.assert_close(wrapper.classify_features(a),enc.classify_features(native[:1]))
        torch.testing.assert_close(wrapper.classify_features(b),enc.classify_features(native[1:]))
