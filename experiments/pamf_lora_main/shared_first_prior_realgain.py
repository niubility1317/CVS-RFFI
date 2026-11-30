"""Train a first DURA prior and real spectral transport of its incremental update."""

import argparse
import copy
import math
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main import shared_crossfit_action as previous
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_learned_physical_gain as learned
from experiments.pamf_lora_main import shared_scratch_train as source
from experiments.pamf_lora_main import shared_spectral_precision as native
from experiments.pamf_lora_main import shared_warm_prior_gain as r17
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.shared_paired_regret import measure
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main.shared_spectral_retention import margin


SEED = 2026120159
RUN = f'20261201-phase1-shared-first-prior-realgain-s{SEED}-r01'
MODULE = 'experiments.pamf_lora_main.shared_first_prior_realgain'
PANEL = base.ScreenPanel(RUN, 'first_prior_realgain', SEED+2, 'rtl_5', 1000,
    exclude_wisig_runs=(*previous.PANEL.exclude_wisig_runs, previous.RUN),
    wisig_rx='8-8', wisig_blind=7200, comparisons=('ungained_first_prior_increment',))
STEPS, CAP = 1200, .25
POOL = {'lora': 4096, 'wisig': 12000}
BATCH = {'lora': 4, 'wisig': 16}


def transport(anchor, normalized_delta, scale):
    delta = scale*normalized_delta
    cap = (CAP*packet_scale(anchor)/packet_scale(delta)).clamp_max(1)
    return anchor+cap*delta


def spectrum(wave, width):
    return torch.fft.fft(wave.unflatten(-1, (-1, width)), norm='ortho')


def band_power(spectrum_value, packet_power):
    width = spectrum_value.shape[-1]
    band = spectrum_value.abs().square().unflatten(-1, (base.BANDS, width//base.BANDS)).mean((1, 3))
    return (band/packet_power).log1p().clamp_max(8)


class FirstPriorRealGain(nn.Module):
    """Initialize the new proposal from the lawful R17 first-stage prior."""

    def __init__(self, original_prior):
        super().__init__()
        self.prior = copy.deepcopy(original_prior).requires_grad_(True)
        self.spectral_gain = nn.Sequential(
            nn.Conv1d(5, 24, 3, padding=1, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(24, 16, 3, padding=1, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(16, 1, 1),
        )
        nn.init.zeros_(self.spectral_gain[-1].weight)
        nn.init.zeros_(self.spectral_gain[-1].bias)

    def forward(self, anchor, observed, scale, coarse, warm, phase, initial_features, variance, action):
        proposed = r17.stage(self.prior, observed, coarse, coarse, variance, action)
        difference = (proposed-warm)*phase
        width = min(1024, observed.shape[-1])
        native_delta = spectrum(difference, width)
        info = torch.cat((initial_features, band_power(native_delta, packet_scale(observed).square())[:,None]),1)
        change = F.interpolate(self.spectral_gain(info).tanh(), size=width, mode='linear', align_corners=False)
        spectral_increment = math.log(2)*change
        gained = difference+torch.fft.ifft(torch.expm1(spectral_increment)*native_delta, norm='ortho').flatten(-2)
        return transport(anchor,difference,scale), transport(anchor,gained,scale)


@torch.no_grad()
def encode(received, prepare):
    anchor, observed, scale, coarse, warm, original, real, variance, action = prepare(received)
    reference = anchor/scale
    width = min(1024, observed.shape[-1])
    power = packet_scale(observed).square()
    phase = learned.phase_to(warm,reference)
    real_alignment = learned.phase_to(real,original)
    disagreement = real*real_alignment-original
    known = tuple(band_power(spectrum(signal,width),power) for signal in (observed,reference,disagreement))
    noise = (variance.log().clamp(-16,4)/8)[:,None].expand_as(known[0])
    return anchor, observed, scale, coarse, warm, phase, torch.stack((*known,noise),1), variance, action


def fixed_proof(dataset):
    return dict(status='SOURCE_FROZEN',run_id=RUN,dataset=dataset,seed=SEED,steps=STEPS,
                batch=BATCH[dataset],source_pool=POOL[dataset],source_simulation_seed=SEED+1,
                native_length=native.NATIVE_LENGTH[dataset],source='U_s',target_reads=0,V_reads=0,TX_reads=0,
                initialization='copy of source-eligible R17 first prior, unit real spectral gain',
                teacher='W24 E104' if dataset=='lora' else 'Tri-SIG-TIME SSL F0 default head',
                anchor='original native real gain' if dataset=='lora' else 'source-selected original R17',
                pseudo_threshold=learned.PSEUDO_MIN,selection='fixed final update')


def bind(rt, dataset):
    packets, ids = source.source_data(rt,dataset)
    reader = source_teacher(rt,dataset)
    cores, prepare, _ = r17.load_backbone(Path(rt['project']),dataset)
    return packets, ids, reader, prepare, FirstPriorRealGain(cores[0]).to(DEVICE)


@torch.no_grad()
def make_replay(packets, ids, dataset, prepare, reader):
    clean, received, clean_mask, positions = native.source_views(packets,ids,dataset,count=POOL[dataset],seed=SEED+1)
    cached = None
    batch = base.ROWS[dataset][2]
    for start in range(0,len(positions),batch):
        part = slice(start,start+batch)
        *terms, action = encode(as_complex(received[part]),prepare)
        reference = as_complex(clean[part])
        confidence,label = reader(reference).softmax(-1).max(-1)
        clean_view = torch.tensor(clean_mask[part].tolist(),dtype=torch.bool,device=DEVICE)
        inputs = (*terms, action.kernel, action.main, action.image, reference, label,
                  confidence>=learned.PSEUDO_MIN, margin(reader(terms[0]),label), clean_view)
        if cached is None:
            cached = tuple(value.new_empty((len(positions),*value.shape[1:])) for value in inputs)
        for bank,value in zip(cached,inputs,strict=True):
            bank[part].copy_(value)
    if not all(torch.isfinite(value).all() for value in cached):
        raise FloatingPointError('Nonfinite same-pair first-prior training replay')
    accepted, baseline, clean_view = cached[-3:]
    choices = (accepted & (baseline<=0) & ~clean_view, accepted & (baseline>0) & ~clean_view,clean_view)
    strata = tuple(mask.nonzero().flatten() for mask in choices)
    if any(len(group)==0 for group in strata):
        raise ValueError('Expected nonempty source repair, protection, and clean strata')
    return cached, strata, positions


def fit(rt, dataset):
    started = monotonic()
    torch.manual_seed(SEED)
    packets, ids, reader, prepare, model = bind(rt,dataset)
    with torch.no_grad():
        source_sample = as_complex(packets[np.asarray(ids[:2])])
        *terms, action = encode(source_sample,prepare)
        cached = Action(action.kernel,action.main,action.image)
        torch.testing.assert_close(cached(source_sample),action(source_sample),atol=2e-6,rtol=2e-6)
        torch.testing.assert_close(cached.adjoint(source_sample),action.adjoint(source_sample),atol=2e-6,rtol=2e-6)
        direct, restored = model(*terms,cached)
        if restored.shape!=(2,native.NATIVE_LENGTH[dataset]) or not torch.isfinite(reader(restored)).all():
            raise ValueError('Invalid native IQ or logits in the real no-query source smoke')
        for output in (direct,restored):
            torch.testing.assert_close(output,terms[0],atol=2e-6,rtol=2e-6)
    print('FIRST_PRIOR_REALGAIN_SOURCE_SMOKE',dataset,'PASS',flush=True)
    bank, strata, positions = make_replay(packets,ids,dataset,prepare,reader)
    print('FIRST_PRIOR_REALGAIN_SOURCE_REPLAY',dataset,[len(group) for group in strata],flush=True)
    generator = torch.Generator(device=DEVICE).manual_seed(SEED+3)
    size = BATCH[dataset]
    each = (size//2,size//4,size//4)
    optimizer = torch.optim.AdamW(
        [{'params':model.prior.parameters(),'lr':1e-4},
         {'params':model.spectral_gain.parameters(),'lr':3e-4}],weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=1e-5)
    for step in range(1,STEPS+1):
        chosen = torch.cat(tuple(group[torch.randint(len(group),(n,),device=DEVICE,generator=generator)]
                                 for group,n in zip(strata,each,strict=True)))
        (*terms,kernel,main,image,clean,label,accepted,baseline,clean_view) = (value[chosen] for value in bank)
        _, restored = model(*terms,Action(kernel,main,image))
        loss = learned.fidelity_loss(reader,restored,terms[0],clean,label,accepted,baseline,clean_view)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        prior_norm = torch.nn.utils.clip_grad_norm_(model.prior.parameters(),1.,error_if_nonfinite=True)
        gain_norm = torch.nn.utils.clip_grad_norm_(model.spectral_gain.parameters(),1.,error_if_nonfinite=True)
        if not torch.isfinite(loss) or (step==1 and not bool(prior_norm>0)):
            raise FloatingPointError('Expected finite optimization and a nonzero first-prior gradient')
        optimizer.step()
        scheduler.step()
        if step==1 or step%100==0:
            print('FIRST_PRIOR_REALGAIN_TRAIN',dataset,step,float(loss.detach()),float(prior_norm),float(gain_norm),flush=True)
    torch.cuda.synchronize()
    proof = fixed_proof(dataset)
    proof.update(params=sum(p.numel() for p in model.parameters()),
                 gain_params=sum(p.numel() for p in model.spectral_gain.parameters()),
                 seconds=monotonic()-started,peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                 pseudo_labels=int(bank[-3].sum()),group_counts=[len(g) for g in strata],
                 teacher_forward_samples=2*len(positions)+size*STEPS+2)
    folder = Path(rt['run_root'])/'source'/dataset
    folder.mkdir(parents=True,exist_ok=False)
    with (folder/'source_positions.npy').open('xb') as stream:
        np.save(stream,positions,allow_pickle=False)
    torch.save(dict(proof=proof,weights=model.state_dict()),folder/'gain.pt')
    write(folder/'fit.json',proof)


def predict(rt, dataset):
    root = Path(rt['run_root'])
    for name in base.ROWS:
        proof = read(root/'source'/name/'fit.json')
        if any(proof.get(key)!=value for key,value in fixed_proof(name).items()):
            raise ValueError('Expected both independently trained source-final weights')
    folder = root/'source'/dataset
    proof = read(folder/'fit.json')
    saved = torch.load(folder/'gain.pt',map_location=DEVICE,weights_only=True)
    if saved['proof']!=proof:
        raise ValueError('Wrong fixed first-prior real-gain checkpoint')
    packets,ids,reader,prepare,model = bind(rt,dataset)
    model.load_state_dict(saved['weights'],strict=True)
    model.eval().requires_grad_(False)

    @torch.no_grad()
    def restore(received):
        return model(*encode(received,prepare))

    probe = packets[np.asarray(ids[:2])]
    measure(reader,restore,probe,folder/'b1.json')
    lora_code = Path(rt['release_root'])/'code' if dataset=='lora' and rt.get('fast_lora') else None
    base.predict_on_panel(rt,dataset,PANEL,restore,reader,probe,proof['params'],lora_code=lora_code)


def worker(runtime,dataset,phase):
    rt = read(runtime)
    if rt['run_id']!=RUN or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(rt['gpu_by_dataset'][dataset]):
        raise ValueError('Expected the preregistered first-prior row and GPU')
    numerical_policy()
    (fit if phase=='fit' else predict)(rt,dataset)


def dispatch(runtime):
    learned.dispatch_pipeline(runtime,(RUN,),MODULE)


def publish(repo,output,context,ssh_config,gpu,wisig_gpu):
    learned.publish_pipeline(repo,output,context,ssh_config,gpu,RUN,MODULE,PANEL.exclude_wisig_runs,
                             wisig_gpu=wisig_gpu,fast_lora=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    commands.add_parser('dispatch').add_argument('runtime',type=Path)
    work = commands.add_parser('worker')
    work.add_argument('runtime',type=Path)
    work.add_argument('dataset',choices=tuple(base.ROWS))
    work.add_argument('phase',choices=('fit','predict'))
    release = commands.add_parser('publish')
    for flag in ('repo','output','context','ssh-config'):
        release.add_argument('--'+flag,type=Path,required=True)
    for flag in ('gpu','wisig-gpu'):
        release.add_argument('--'+flag,type=int,required=True)
    args = vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'publish':publish}[args.pop('command')](**args)


if __name__=='__main__':
    main()
