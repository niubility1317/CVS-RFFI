import json
from pathlib import Path
import numpy as np
import torch
from experiments.osr.cpar_repair import ARMS,Student,choose,profile
from experiments.osr.rffi_ground import draw_batches
from experiments.osr.rffi_models import CPAR,augment

cfg=json.loads(Path('configs/cpar_repair.json').read_text(encoding='utf-8'))
c=cfg['cpar']


def test_fail_closed_and_prefer_unchanged():
    ok=dict(step=800,train=.95,val=.9,tx=[.9]*6)
    bad=dict(ok,tx=[.99]*5+[.5])
    runs={a:[bad,dict(ok,step=400),dict(ok,train=.85),dict(ok,val=.8)] for a in ARMS}
    assert choose(runs,c) is None
    runs['temporal'].append(dict(ok,val=.99))
    runs['centered'].append(dict(ok,val=.99))
    assert choose(runs,c) is None
    runs['base']+=[ok,dict(ok,step=2100,val=.91),dict(ok,step=4200,val=.91)]
    result=choose(runs,c)
    assert result['arm']=='base' and result['record']['step']==2100


def test_scratch_control_and_snr():
    torch.set_num_threads(1)
    x=torch.randn(8,2,256)
    torch.manual_seed(1)
    ref=CPAR().eval()
    torch.manual_seed(1)
    test=Student('base',c['bias']).eval()
    torch.testing.assert_close(ref(x),test(x),atol=0,rtol=0)
    for a in ('noise','init','both'):
        model=Student(a,c['bias']).eval()
        ref.load_state_dict(model.state_dict(),strict=True)
        torch.testing.assert_close(ref(x),model(x),atol=0,rtol=0)
    for a in ARMS:
        z=Student(a,c['bias'])(x)
        assert z.shape==(8,128) and torch.isfinite(z).all()
    torch.manual_seed(2)
    y=augment(x,8,False,profile('base'))
    torch.manual_seed(2)
    t=augment(x,8,False,profile('noise'))
    assert (y-t).square().mean()>.04


def test_complete_schedule():
    rows=list(draw_batches(cfg['seed'],c,401))
    assert len(rows)==20
    for _,groups in rows:
        assert np.array_equal(np.sort(np.concatenate([i for i,u in groups])),np.arange(6300))
    u=np.concatenate([u for _,groups in rows for i,u in groups if u is not None])
    assert len(u)==228000 and len(np.unique(u))==56700
