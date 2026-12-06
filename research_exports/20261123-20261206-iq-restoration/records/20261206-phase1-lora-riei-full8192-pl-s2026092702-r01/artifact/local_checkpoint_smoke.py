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
from experiments.pamf_lora_main import native_iq_full8192_riei as candidate

source = 'n607-project:/releases/20261122-phase1-lora-full-aligned-data-r01-release/data/source'
satellite = 'n607-project:/runs/20261204-phase1-lora-author-w24sat-pl-m3-r01/L_s_satellite_raw.npy'
code = '''import sys, numpy as np
from pathlib import Path
root=Path(%r)
x=np.load(root/'L_s_packets.npy',mmap_mode='r',allow_pickle=False)[:32]
u=np.load(root/'U_s_packets.npy',mmap_mode='r',allow_pickle=False)[:32]
s=np.load(%r,mmap_mode='r',allow_pickle=False)[0,:32]
with np.load(root/'L_s_metadata.npz',allow_pickle=False) as m:
    y=m['y'][:32].copy(); rx=m['rx_i'][:32].copy()
np.savez_compressed(sys.stdout.buffer,x=x,u=u,s=s,y=y,rx=rx)
''' % (source, satellite)
remote_python = '<host-home>/.conda/envs/CVS-RFFI/bin/python'
conn = [r'C:/Program Files/Git/usr/bin/ssh.exe','-F','project:/tools/n607_ssh_config','-T','-o','BatchMode=yes',
        '-o','ConnectTimeout=10','N607']
raw = subprocess.check_output([*conn, remote_python+' -c '+shlex.quote(code)], timeout=60, creationflags=subprocess.CREATE_NO_WINDOW)
with np.load(BytesIO(raw), allow_pickle=False) as data:
    x,u,s,y,rx = (data[k].copy() for k in ('x','u','s','y','rx'))
config = {'ibrff_model_root': str(REFERENCES/'20261019-phase1-ibrff-author-manysig-s2023-r02/release/model_source'),
          'sdg_model_root': str(REFERENCES/'sdg_model_source')}
base._numerics()
train.configure_common()
candidate.configure()

torch.manual_seed(2026092702)
np.random.seed(2026092702)
if not torch.cuda.is_available():
    raise RuntimeError('Local CUDA is unavailable for the batch-32 smoke')
torch.cuda.set_per_process_memory_fraction(6*1024**3/torch.cuda.get_device_properties(0).total_memory,0)
model = models.build('riei', config).cuda()
clean,unlabeled,sat = (train.iq_tensor(arr,'riei','cuda:0') for arr in (x,u,s))
aug = None
labels = base._tensor_labels(y,'cuda:0')
receivers = base._tensor_labels(rx,'cuda:0')
opt,enc = train._optimizers(model,'riei',0.0001)
tool = common._native_tools('riei',config)
if isinstance(tool,torch.nn.Module):
    tool = tool.cuda()
common.THRESHOLD = 0.
loss,accepted = common._step(model,'riei',clean,aug,sat,labels,receivers,unlabeled,opt,enc,1,tool)
assert accepted == 32
checkpoint=ROOT/'source_riei_checkpoint_all_pl_smoke.pt'
torch.save({'state_dict':model.state_dict(),'target_reads':0,'U_truth_reads':0},checkpoint)
restored=models.build('riei',config).cuda().eval()
restored.load_state_dict(base._load(checkpoint,'cuda:0')['state_dict'],strict=True)
with torch.no_grad():
    logits=models.identity(restored,'riei',clean)
assert logits.shape==(32,10) and torch.isfinite(logits).all()
summary={'status':'PASS','input':list(clean.shape),'loss':loss,'accepted':accepted,
         'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'target_reads':0,'U_truth_reads':0}
(ROOT/'local_riei_checkpoint_smoke.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
print(json.dumps(summary),flush=True)
