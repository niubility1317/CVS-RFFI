from copy import deepcopy
from io import BytesIO
from pathlib import Path
import json
import shlex
import subprocess
import sys

import numpy as np
import torch

REPO = Path('n607-project:/lora-pamf-tri-tuning/standard_ce_baselines_20261010')
ROOT = Path(__file__).parent
REFERENCES = Path('project:/local_artifacts/rffi_dg_research_20261019')
sys.path.insert(0, str(REPO))
from experiments.pamf_lora_main import native_iq_models as models
from experiments.pamf_lora_main import native_iq_train as train
from experiments.pamf_lora_main import cis_comparison_train as common
from experiments.pamf_lora_main import ra_author_pl as base
from experiments.star_pamf_practical import training as star
from experiments.star_pamf_practical.model import Domain_Classifier

source = 'n607-project:/releases/20261122-phase1-lora-full-aligned-data-r01-release/data/source'
satellite = 'n607-project:/runs/20261204-phase1-lora-author-w24sat-pl-m3-r01/L_s_satellite_raw.npy'
code = '''import sys, numpy as np
from pathlib import Path
root=Path(%r)
x=np.load(root/'L_s_packets.npy',mmap_mode='r',allow_pickle=False)[:4]
u=np.load(root/'U_s_packets.npy',mmap_mode='r',allow_pickle=False)[:4]
s=np.load(%r,mmap_mode='r',allow_pickle=False)[0,:4]
with np.load(root/'L_s_metadata.npz',allow_pickle=False) as m:
    y=m['y'][:4].copy(); rx=m['rx_i'][:4].copy()
with np.load(root/'U_s_metadata.npz',allow_pickle=False) as m:
    urx=m['rx_i'][:4].copy()
np.savez_compressed(sys.stdout.buffer,x=x,u=u,s=s,y=y,rx=rx,urx=urx)
''' % (source, satellite)
remote_python = '<host-home>/.conda/envs/CVS-RFFI/bin/python'
conn = ['ssh', '-F', 'project:/tools/n607_ssh_config', '-T', '-o', 'BatchMode=yes',
        '-o', 'ConnectTimeout=10', 'N607']
raw = subprocess.check_output([*conn, remote_python + ' -c ' + shlex.quote(code)], timeout=60)
with np.load(BytesIO(raw), allow_pickle=False) as data:
    x, u, s, y, rx, urx = (data[k].copy() for k in ('x', 'u', 's', 'y', 'rx', 'urx'))
checkpoint = ROOT/'source_sdg_previous.pt'
subprocess.run(['scp', '-F', 'project:/tools/n607_ssh_config', '-o', 'BatchMode=yes',
    'N607:n607-project:/runs/20261204-phase1-lora-cis-comparisons-pl-m18-r01/F/sdg-2026092702/stage1.pt',
    str(checkpoint)], check=True, timeout=60)
config = {'ibrff_model_root': str(REFERENCES/'20261019-phase1-ibrff-author-manysig-s2023-r02/release/model_source'),
          'sdg_model_root': str(REFERENCES/'sdg_model_source')}
base._numerics()
train.configure_common()
labels = base._tensor_labels(y, 'cpu')
receivers = base._tensor_labels(rx, 'cpu')
u_receivers = base._tensor_labels(urx, 'cpu')
results = {}
for method in models.METHODS:
    torch.manual_seed(2026092702)
    model = models.build(method, config).cpu()
    clean, unlabeled, sat = (train.iq_tensor(arr, method, 'cpu') for arr in (x, u, s))
    if method == 'star_b':
        model.eval()
        models.identity(model, method, clean)
        teacher = deepcopy(model).eval().requires_grad_(False)
        cfg = train.replace(star.RECIPE, cross_rx_identity_weight=.20, labeled_ce_floor=.30,
                            label_batch=4, unlabeled_batch=4)
        domain = Domain_Classifier(5)
        optimizer = torch.optim.Adam(list(model.parameters()) + list(domain.parameters()), lr=.001)
        model.train()
        loss, accepted = star.objective(model, domain, (clean, sat, labels),
            (unlabeled, unlabeled, u_receivers), teacher, 1., 6, cfg,
            labeled_receivers=receivers)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    else:
        tool = common._native_tools(method, config)
        opt, enc = train._optimizers(model, method, train.BUDGETS[method][2])
        augmented = train._sdg_augment(x, np.arange(4), 'cpu') if method == 'sdg' else None
        loss, accepted = common._step(model, method, clean, augmented, sat, labels, receivers,
                                      unlabeled, opt, enc, train.BUDGETS[method][3], tool)
    path = ROOT / ('local_step_' + method + '.pt')
    torch.save({'state_dict': model.state_dict(), 'target_reads': 0, 'U_truth_reads': 0}, path)
    saved = base._load(path, 'cpu')
    restored = models.build(method, config).cpu().eval()
    restored.load_state_dict(saved['state_dict'], strict=True)
    with torch.no_grad():
        logits = models.identity(restored, method, clean)
    assert logits.shape == (4, 10) and torch.isfinite(logits).all()
    if method == 'sdg':
        previous = base._load(checkpoint, 'cpu')
        restored.load_state_dict(previous['state_dict'], strict=True)
        with torch.no_grad():
            previous_logits = models.identity(restored, method, clean)
        assert previous_logits.shape == (4, 10) and torch.isfinite(previous_logits).all()
    results[method] = {'shape': list(clean.shape), 'finite_logits': True,
                       'finite_loss': bool(np.isfinite(float(loss))), 'accepted': int(accepted)}
    print('LOCAL_REAL_SOURCE_PASS', method, results[method], flush=True)
summary = {'status': 'PASS', 'real_source': True, 'real_checkpoint': 'prior SDG source-only',
           'target_reads': 0, 'U_truth_reads': 0, 'methods': results}
(ROOT/'local_smoke_result.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
