from copy import deepcopy
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import json
import shlex
import subprocess
import sys

import numpy as np
import torch

REPO=Path('n607-project:/lora-pamf-tri-tuning/standard_ce_baselines_20261010')
ROOT=Path(__file__).parent
sys.path.insert(0,str(REPO))
from experiments.pamf_lora_main import native_iq_models as models
from experiments.pamf_lora_main import native_iq_train as train
from experiments.pamf_lora_main import native_iq_full8192_star_b_pl095 as warm
from experiments.pamf_lora_main import ra_author_pl as base
from experiments.star_pamf_practical import training as star
from experiments.star_pamf_practical.model import Domain_Classifier

source='n607-project:/releases/20261122-phase1-lora-full-aligned-data-r01-release/data/source'
sat='n607-project:/runs/20261204-phase1-lora-author-w24sat-pl-m3-r01/L_s_satellite_raw.npy'
usat='n607-project:/runs/20261204-phase1-lora-cis-comparisons-pl-m18-r01/U_s_satellite_raw.npy'
code='''import sys,numpy as np
from pathlib import Path
r=Path(%r)
x=np.load(r/'L_s_packets.npy',mmap_mode='r',allow_pickle=False)[:16]
u=np.load(r/'U_s_packets.npy',mmap_mode='r',allow_pickle=False)[:32]
v=np.load(r/'V_packets.npy',mmap_mode='r',allow_pickle=False)[:32]
s=np.load(%r,mmap_mode='r',allow_pickle=False)[0,:16]
us=np.load(%r,mmap_mode='r',allow_pickle=False)[:32]
with np.load(r/'L_s_metadata.npz',allow_pickle=False) as m:
    y=m['y'][:16].copy();rx=m['rx_i'][:16].copy()
with np.load(r/'U_s_metadata.npz',allow_pickle=False) as m:
    urx=m['rx_i'][:32].copy()
with np.load(r/'V_metadata.npz',allow_pickle=False) as m:
    vy=m['y'][:32].copy();vrx=m['rx_i'][:32].copy()
np.savez_compressed(sys.stdout.buffer,x=x,u=u,v=v,s=s,us=us,y=y,rx=rx,urx=urx,vy=vy,vrx=vrx)
'''%(source,sat,usat)
python='<host-home>/.conda/envs/CVS-RFFI/bin/python'
conn=[r'C:/Program Files/Git/usr/bin/ssh.exe','-F','project:/tools/n607_ssh_config','-T','-o','BatchMode=yes',
      '-o','ConnectTimeout=10','N607']
raw=subprocess.check_output([*conn,python+' -c '+shlex.quote(code)],timeout=60,creationflags=subprocess.CREATE_NO_WINDOW)
with np.load(BytesIO(raw),allow_pickle=False) as data:
    x,u,v,s,us,y,rx,urx,vy,vrx=(data[k].copy() for k in ('x','u','v','s','us','y','rx','urx','vy','vrx'))
def mark(label):
    torch.cuda.synchronize()
    print('PEAK',label,'allocated',torch.cuda.memory_allocated(),'peak',torch.cuda.max_memory_allocated(),'reserved',torch.cuda.max_memory_reserved(),flush=True)
    torch.cuda.reset_peak_memory_stats()
base._numerics()
from contextlib import nullcontext
from torch.utils.checkpoint import checkpoint
from torch.nn import functional as F
from experiments.pamf_lora_main.native_iq_full8192_adapter import preserve_bn_during_recompute
from experiments.star_pamf_practical.view_bn import encode_view as original_encode_view, view_context

def segmented_encode_view(encoder, x, view):
    if not torch.is_grad_enabled() or not encoder.training:
        return original_encode_view(encoder, x, view)
    def group1(z):
        return encoder.maxpool1(encoder.batchnorm1(F.relu(encoder.conv1(z))))
    def group2(z):
        z=encoder.maxpool2(encoder.batchnorm2(F.relu(encoder.conv2(z))))
        return encoder.batchnorm21(F.relu(encoder.conv21(z)))
    def group3(z):
        z=encoder.maxpool3(encoder.batchnorm3(F.relu(encoder.conv3(z))))
        return encoder.batchnorm31(F.relu(encoder.conv31(z)))
    def group4(z):
        z=encoder.maxpool4(encoder.batchnorm4(F.relu(encoder.conv4(z))))
        z=encoder.batchnorm5(F.relu(encoder.conv5(z)))
        return encoder.maxpool6(encoder.batchnorm6(F.relu(encoder.conv6(z))))
    def group5(z):
        z=encoder.maxpool7(encoder.batchnorm7(F.relu(encoder.conv7(z))))
        return encoder.batchnorm71(F.relu(encoder.conv71(z)))
    def group6(z):
        z=encoder.maxpool8(encoder.batchnorm8(F.relu(encoder.conv8(z))))
        z=encoder.maxpool9(encoder.batchnorm9(F.relu(encoder.conv9(z))))
        z=encoder.flatten(z)
        return F.relu(encoder.linear2(F.relu(encoder.linear1(z))))
    for fn in (group1,group2,group3,group4,group5,group6):
        def apply(y, fn=fn):
            with view_context(encoder, view):
                return fn(y)
        x=checkpoint(apply,x,use_reentrant=False,preserve_rng_state=True,
                     context_fn=lambda:(nullcontext(),preserve_bn_during_recompute(encoder)))
    return x
warm.configure()
star.encode_view = segmented_encode_view
original_objective = star.objective
def offloaded_objective(*args, **kwargs):
    with torch.autograd.graph.save_on_cpu(pin_memory=True):
        return original_objective(*args, **kwargs)
star.objective = offloaded_objective
torch.manual_seed(2026092702)
torch.cuda.set_per_process_memory_fraction(11*1024**3/torch.cuda.get_device_properties(0).total_memory,0)
clean,sat,unlabeled,unlabeled_sat=(train.iq_tensor(a,'star_b','cuda:0') for a in (x,s,u,us))
labels=base._tensor_labels(y,'cuda:0')
receivers=base._tensor_labels(rx,'cuda:0')
u_receivers=base._tensor_labels(urx,'cuda:0')
model=models.build('star_b',{}).cuda()
domain=Domain_Classifier(5).cuda()
models.identity(model,'star_b',clean)
mark('init-identity')
teacher=deepcopy(model).eval().requires_grad_(False)
train._star_reestimate(teacher,x,s,'cuda:0')
mark('teacher-reestimate')
temperature,calibration=train._star_calibrate(teacher,(v,vy,vrx),'cuda:0')
mark('teacher-calibrate')
cfg=replace(star.RECIPE,cross_rx_identity_weight=.2,labeled_ce_floor=.3,label_batch=16,
            unlabeled_batch=32,pseudo_threshold=0.)
opt,dopt=train._star_optimizers(model,domain,cfg,{'star_model_weight_decay':0.})
model.train()
loss,accepted=star.objective(model,domain,(clean,sat,labels),(unlabeled,unlabeled_sat,u_receivers),
                             teacher,temperature,41,cfg,labeled_receivers=receivers)
mark('objective-forward')
assert torch.isfinite(loss) and int(accepted)==32 and calibration['samples']==32
opt.zero_grad(set_to_none=True)
dopt.zero_grad(set_to_none=True)
loss.backward()
mark('backward')
opt.step()
dopt.step()
path=ROOT/'star_segment_source_smoke.pt'
torch.save({'state_dict':model.state_dict(),'target_reads':0,'U_truth_reads':0},path)
restored=models.build('star_b',{}).cuda().eval()
restored.load_state_dict(base._load(path,'cuda:0')['state_dict'],strict=True)
with torch.no_grad():
    logits=models.identity(restored,'star_b',clean)
mark('restore-eval')
assert logits.shape==(16,10) and torch.isfinite(logits).all()
summary={'status':'PASS','L_input':list(clean.shape),'U_input':list(unlabeled.shape),
         'accepted':int(accepted),'smoke_threshold':0.,'training_threshold':star.RECIPE.pseudo_threshold,
         'teacher_epoch':star.RECIPE.frozen_teacher_epoch,'model_weight_decay':opt.defaults['weight_decay'],'peak_gpu_bytes':torch.cuda.max_memory_allocated(),
         'target_reads':0,'U_truth_reads':0}
(ROOT/'local_star_segment_smoke.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
print(json.dumps(summary),flush=True)
