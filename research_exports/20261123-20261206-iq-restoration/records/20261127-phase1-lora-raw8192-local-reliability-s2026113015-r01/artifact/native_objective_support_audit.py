
import importlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

project=Path.cwd()
run=sys.argv[1]
release=project/'releases'/f'{run}-release'
rt=json.loads((release/'runtime.json').read_bytes())
reference=Path(rt['w24_release_root'])
os.chdir(reference)
sys.path.insert(0,str(reference))
pkg=importlib.import_module('experiments.pamf_lora_main')
pkg.__path__.append(str(release/'experiments/pamf_lora_main'))
from experiments.pamf_lora_main import w24_joint_pamf as joint
from experiments.pamf_lora_main import w24_native_training as native

device='cuda:0'
torch.backends.cuda.matmul.allow_tf32=False
contract,reader,_,tracker=joint.boot(rt,device)
source=Path(rt['source_root'])
net=native.task_model(None,device)
native.load_stage(project/'runs'/native.TASK_RUN,native.TASK,contract,net.core,device)
net.eval().requires_grad_(False)
projector=native.build_projector(tracker,device)
reader.eval().requires_grad_(False)
l,u=(joint.source_role(source,contract,role)[0] for role in ('L_s','U_s'))
labels=joint.training_labels(source,contract)
generic=importlib.import_module('lora_wide_dura_archive.dura_w24_model').condition_waveforms
mix=joint.StrongSourceMix(generic,torch.Generator(device=device).manual_seed(2026113080),device,enabled=True)
rng=torch.Generator(device=device).manual_seed(2026113079)
order=np.random.default_rng(2026113079)
lix=order.choice(len(l),80,replace=False)
uix=order.choice(len(u),80,replace=False)
stats={}
sources=[]

def wave(error,clean):
    ref=torch.fft.fft(clean,norm='ortho').abs().square()
    actual=torch.fft.fft(error,norm='ortho').abs().square()
    spectral=(actual/(.001+ref+.03*ref.mean(-1,keepdim=True))).log1p().mean()
    return .30*spectral+.25*error.abs().square().mean()

def visible(x):
    return x-projector(x)

class ProjectVisible(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return visible(x)
    @staticmethod
    def backward(ctx, gradient):
        return visible(gradient.contiguous())

def fraction(g):
    energy=g.abs().square().sum(-1)
    h=projector(g)
    return (h.abs().square().sum(-1)/energy.clamp_min(1e-12)).tolist()

def cosine(a,b):
    x=(a*b.conj()).real.sum(-1)
    z=a.norm(dim=-1)*b.norm(dim=-1)
    return (x/z.clamp_min(1e-12)).tolist()

for off in range(0,len(lix),8):
    il,iu=lix[off:off+8],uix[off:off+8]
    raw=np.concatenate((l[il],u[iu]))
    clean=joint.tensor(raw.view(np.float32),device).view(torch.complex64)
    clean=clean/native.capture_scale(clean)
    observed=mix(clean.unflatten(-1,(8,1024)),rng).flatten(-2)
    with torch.no_grad():
        y=net(observed)
    y=y.detach().requires_grad_(True)
    e=y-clean
    label=joint.tensor(labels[il],device).long()
    aperture,_=joint.normalize_aperture(tracker.aperture(y))
    logits=reader(aperture[:len(il)])[0]
    aux=F.cross_entropy(logits,label)
    objectives={'full_wave':wave(e,clean),'visible_wave':wave(ProjectVisible.apply(e),visible(clean)),'class':aux}
    gradients={k:torch.autograd.grad(v,y,retain_graph=True)[0].detach() for k,v in objectives.items()}
    qerror=projector(e.detach())
    quality=(qerror.abs().square().sum(-1)/e.detach().abs().square().sum(-1).clamp_min(1e-12))
    sources.extend(quality.tolist())
    for k,g in gradients.items():
        record=stats.setdefault(k,{'hidden_gradient_energy':[],'class_gradient_cosine':[]})
        n=len(il)
        g=g[:n]
        record['hidden_gradient_energy'].extend(fraction(g.contiguous()))
        record['class_gradient_cosine'].extend(cosine(g,gradients['class'][:n]))

summary={k:{d:np.quantile(v,[.1,.5,.9]).tolist() for d,v in x.items()} for k,x in stats.items()}
print(json.dumps(dict(n_source_label=80,n_source_unlabel=80,known_labels_only_L_s=True,
                      hidden_U_TX_reads=0,target_reads=0,source_V_reads=0,optimizer_updates=0,
                      waveform_error_fraction_hidden=np.quantile(sources,[.1,.5,.9]).tolist(),gradient_stats=summary)))
