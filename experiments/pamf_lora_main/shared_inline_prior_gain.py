"""Train a signed spectral alignment in the first prior of the actual R17 recurrence."""

import argparse
import copy
import math
import os
from functools import partial
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main import shared_first_prior_realgain as previous
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_learned_physical_gain as learned
from experiments.pamf_lora_main import shared_scratch_train as source
from experiments.pamf_lora_main import shared_spectral_precision as native
from experiments.pamf_lora_main import shared_warm_prior_gain as r17
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.shared_first_prior_realgain import band_power, spectrum, transport
from experiments.pamf_lora_main.shared_paired_regret import measure
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main.shared_spectral_retention import margin


SEED = 2026120173
RUN = f'20261201-phase1-shared-inline-prior-gain-s{SEED}-r01'
MODULE = 'experiments.pamf_lora_main.shared_inline_prior_gain'
PANEL = base.ScreenPanel(RUN, 'inline_prior_gain', SEED+2, 'rtl_6', 1000,
    exclude_wisig_runs=(*previous.PANEL.exclude_wisig_runs, previous.RUN),
    wisig_rx='8-8', wisig_blind=7200, comparisons=('ungained_inline_prior',))
STEPS = 1200
SOURCE_SIM_SEED = previous.SEED+1


def spectral_gain_head():
    head = nn.Sequential(
        nn.Conv1d(5, 24, 3, padding=1, padding_mode='circular'), nn.SiLU(),
        nn.Conv1d(24, 16, 3, padding=1, padding_mode='circular'), nn.SiLU(),
        nn.Conv1d(16, 1, 1),
    )
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


def gain_edit(head, features, innovation, observed):
    evidence = band_power(innovation, packet_scale(observed).square())[:, None]
    coefficient = head(torch.cat((features, evidence), 1)).tanh()
    coefficient = F.interpolate(coefficient, size=innovation.shape[-1], mode='linear', align_corners=False)
    edit = torch.expm1(math.log(1.5)*coefficient)*innovation
    return torch.fft.ifft(edit, norm='ortho').flatten(-2)


class InlinePriorGain(nn.Module):
    def __init__(self, reference_prior):
        super().__init__()
        self.prior = copy.deepcopy(reference_prior).requires_grad_(True)
        self.gain = spectral_gain_head()

    def forward(self, frozen_tail, anchor, observed, scale, coarse, original, phase, real_reference,
                features, variance, action, *, include_diagnostic=False):
        native_prior = r17.prior(self.prior, observed, coarse, coarse, variance, action)
        width = min(1024, observed.shape[-1])
        innovation = spectrum(native_prior-real_reference, width)
        first_prior = native_prior+gain_edit(self.gain, features, innovation, observed)

        def finish(proposal):
            current = r17.solve(observed, coarse, proposal, variance, action)
            for prior in frozen_tail:
                current = r17.stage(prior, observed, coarse, current, variance, action)
            return transport(anchor, phase*(current-original), scale)

        final = finish(first_prior)
        if include_diagnostic:
            return finish(native_prior), final
        return final


def anchor_features(anchor, observed, scale, coarse, original, real, variance):
    width = min(1024, observed.shape[-1])
    reference = anchor/scale
    phase = learned.phase_to(original, reference)
    real_reference = real*learned.phase_to(real, coarse)
    packet_power = packet_scale(observed).square()
    signals = (observed, reference, real_reference-original)
    known = tuple(band_power(spectrum(signal, width), packet_power) for signal in signals)
    noise = (variance.log().clamp(-16, 4)/8)[:, None].expand_as(known[0])
    return phase, real_reference, torch.stack((*known, noise), 1)


@torch.no_grad()
def encode(received, prepare):
    anchor, observed, scale, coarse, _, original, real, variance, action = prepare(received)
    phase, real_reference, features = anchor_features(anchor, observed, scale, coarse, original, real, variance)
    return anchor, observed, scale, coarse, original, phase, real_reference, features, variance, action


def fixed_proof(dataset):
    return dict(status='SOURCE_FROZEN', run_id=RUN, dataset=dataset, seed=SEED, steps=STEPS,
                batch=previous.BATCH[dataset], source_pool=previous.POOL[dataset], source_simulation_seed=SOURCE_SIM_SEED,
                native_length=native.NATIVE_LENGTH[dataset], source='U_s', target_reads=0, V_reads=0, TX_reads=0,
                initialization='legal first prior and unit real spectral gain in original three-stage R17',
                teacher='W24 E104' if dataset=='lora' else 'Tri-SIG-TIME SSL F0 default head',
                anchor='original native real gain' if dataset=='lora' else 'source-selected original R17',
                pseudo_threshold=learned.PSEUDO_MIN, selection='fixed final update')


def bind(rt, dataset):
    packets, ids = source.source_data(rt, dataset)
    reader = source_teacher(rt, dataset)
    cores, prepare, _ = r17.load_backbone(Path(rt['project']), dataset)
    return packets, ids, reader, prepare, cores[1:], InlinePriorGain(cores[0]).to(DEVICE)


def bind_restorer(rt, dataset):
    packets, ids, reader, prepare, tail, model = bind(rt, dataset)
    return packets, ids, reader, prepare, model, partial(model, tail)


@torch.no_grad()
def encode_source_pairs(clean, observed, clean_mask, dataset, prepare, reader, *, include_anchor_logits=False,
                        include_clean_logits=False, include_features=False, encoder=encode):
    source_bank = None
    batch = base.ROWS[dataset][2]
    for start in range(0, len(clean), batch):
        subset = slice(start, start+batch)
        *terms, action = encoder(as_complex(observed[subset]), prepare)
        reference = as_complex(clean[subset])
        if include_features:
            clean_logits, clean_features = reader(reference, with_features=True)
            anchor_logits, anchor_features = reader(terms[0], with_features=True)
        else:
            clean_logits, anchor_logits = reader(reference), reader(terms[0])
        confidence, label = clean_logits.softmax(-1).max(-1)
        clean_view = torch.tensor(clean_mask[subset].tolist(), dtype=torch.bool, device=DEVICE)
        fields = (*terms, action.kernel, action.main, action.image, reference)
        if include_features:
            fields = (clean_features, anchor_features, *fields)
        if include_clean_logits:
            fields = (clean_logits, *fields)
        if include_anchor_logits:
            fields += (anchor_logits,)
        fields += (label, confidence>=learned.PSEUDO_MIN, margin(anchor_logits, label), clean_view)
        if source_bank is None:
            source_bank = tuple(field.new_empty((len(clean), *field.shape[1:])) for field in fields)
        for full, field in zip(source_bank, fields, strict=True):
            full[subset].copy_(field)
    if not all(torch.isfinite(item).all() for item in source_bank):
        raise FloatingPointError('Nonfinite same-packet source replay')
    return source_bank


def replay(packets, ids, dataset, prepare, reader):
    clean, observed, clean_mask, positions = native.source_views(
        packets, ids, dataset, count=previous.POOL[dataset], seed=SOURCE_SIM_SEED)
    source_bank = encode_source_pairs(clean, observed, clean_mask, dataset, prepare, reader)
    accepted, baseline, quiet = source_bank[-3:]
    groups = (accepted & (baseline<=0) & ~quiet, accepted & (baseline>0) & ~quiet, quiet)
    groups = tuple(group.nonzero().flatten() for group in groups)
    if any(len(group)==0 for group in groups):
        raise ValueError('Expected nonempty source repair, retention and clean groups')
    return source_bank, groups, positions


def fit(rt, dataset):
    started = monotonic()
    torch.manual_seed(SEED)
    packets, ids, reader, prepare, tail, model = bind(rt, dataset)
    with torch.no_grad():
        sample = as_complex(packets[np.asarray(ids[:2])])
        *inputs, action = encode(sample, prepare)
        cached = Action(action.kernel, action.main, action.image)
        torch.testing.assert_close(cached(inputs[1]), action(inputs[1]), atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(cached.adjoint(inputs[1]), action.adjoint(inputs[1]), atol=2e-6, rtol=2e-6)
        for output in model(tail, *inputs, cached, include_diagnostic=True):
            torch.testing.assert_close(output, inputs[0], atol=2e-6, rtol=2e-6)
            if output.shape!=(2,native.NATIVE_LENGTH[dataset]) or not torch.isfinite(reader(output)).all():
                raise ValueError('Expected finite native source IQ with the default head')
    print('INLINE_PRIOR_GAIN_SOURCE_SMOKE',dataset,'PASS',flush=True)
    bank, groups, positions = replay(packets, ids, dataset, prepare, reader)
    print('INLINE_PRIOR_GAIN_SOURCE_REPLAY',dataset,[len(g) for g in groups],flush=True)
    generator = torch.Generator(device=DEVICE).manual_seed(SEED+3)
    batch = previous.BATCH[dataset]
    per_group = (batch//2,batch//4,batch//4)
    optimizer = torch.optim.AdamW(
        [{'params':model.prior.parameters(),'lr':1e-4},
         {'params':model.gain.parameters(),'lr':3e-4}],weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=1e-5)
    for step in range(1, STEPS+1):
        picks = torch.cat([group[torch.randint(len(group),(n,),device=DEVICE,generator=generator)]
                           for group,n in zip(groups,per_group,strict=True)])
        *inputs, kernel, main, image, reference, label, accepted, baseline, clean_view = (f[picks] for f in bank)
        recovered = model(tail, *inputs, Action(kernel, main, image))
        loss = learned.fidelity_loss(reader,recovered,inputs[0],reference,label,accepted,baseline,clean_view)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        prior = torch.nn.utils.clip_grad_norm_(model.prior.parameters(),1.,error_if_nonfinite=True)
        gain = torch.nn.utils.clip_grad_norm_(model.gain.parameters(),1.,error_if_nonfinite=True)
        if not torch.isfinite(loss) or (step==1 and not bool(prior>0 and gain>0)):
            raise FloatingPointError('Expected finite nonzero gradients into both first-stage heads')
        optimizer.step()
        scheduler.step()
        if step==1 or step%100==0:
            print('INLINE_PRIOR_GAIN_TRAIN',dataset,step,float(loss.detach()),float(prior),float(gain),flush=True)
    torch.cuda.synchronize()
    proof = fixed_proof(dataset)
    proof.update(params=sum(p.numel() for p in model.parameters()),
                 gain_params=sum(p.numel() for p in model.gain.parameters()),seconds=monotonic()-started,
                 pseudo_labels=int(bank[-3].sum()),group_counts=[len(group) for group in groups],
                 teacher_forward_samples=2*len(positions)+batch*STEPS+4,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
    folder = Path(rt['run_root'])/'source'/dataset
    folder.mkdir(parents=True,exist_ok=False)
    with (folder/'source_positions.npy').open('xb') as handle:
        np.save(handle,positions,allow_pickle=False)
    torch.save(dict(proof=proof,weights=model.state_dict()),folder/'gain.pt')
    write(folder/'fit.json',proof)


def predict_on_panel(rt, dataset, panel, expected_proof, *, binder=bind_restorer, encoder=encode):
    root = Path(rt['run_root'])
    for other in base.ROWS:
        candidate = read(root/'source'/other/'fit.json')
        if any(candidate.get(k)!=v for k,v in expected_proof(other).items()):
            raise ValueError('Expected both fixed inline gain checkpoints')
    folder = root/'source'/dataset
    proof = read(folder/'fit.json')
    saved = torch.load(folder/'gain.pt',map_location=DEVICE,weights_only=True)
    if saved['proof']!=proof:
        raise ValueError('Wrong frozen source inline prior')
    packets, ids, reader, prepare, model, apply = binder(rt, dataset)
    model.load_state_dict(saved['weights'],strict=True)
    model.eval().requires_grad_(False)

    @torch.no_grad()
    def restore(received):
        return apply(*encoder(received, prepare), include_diagnostic=True)

    sample = packets[np.asarray(ids[:2])]
    measure(reader, lambda iq:(apply(*encoder(iq, prepare)),), sample, folder/'b1.json')
    lora_code = Path(rt['release_root'])/'code' if dataset=='lora' and rt.get('fast_lora') else None
    base.predict_on_panel(rt,dataset,panel,restore,reader,sample,proof['params'],lora_code=lora_code)


def predict(rt,dataset):
    predict_on_panel(rt,dataset,PANEL,fixed_proof)


def worker(runtime,dataset,phase):
    rt = read(runtime)
    if rt['run_id']!=RUN or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(rt['gpu_by_dataset'][dataset]):
        raise ValueError('Expected the registered solver run and GPU')
    numerical_policy()
    (fit if phase=='fit' else predict)(rt,dataset)


def dispatch(runtime):
    learned.dispatch_pipeline(runtime,(RUN,),MODULE)


def publish(repo,output,context,ssh_config,gpu,wisig_gpu):
    learned.publish_pipeline(repo,output,context,ssh_config,gpu,RUN,MODULE,PANEL.exclude_wisig_runs,
                             wisig_gpu=wisig_gpu,fast_lora=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    sub.add_parser('dispatch').add_argument('runtime',type=Path)
    train = sub.add_parser('worker')
    train.add_argument('runtime',type=Path)
    train.add_argument('dataset',choices=tuple(base.ROWS))
    train.add_argument('phase',choices=('fit','predict'))
    release = sub.add_parser('publish')
    for flag in ('repo','output','context','ssh-config'):
        release.add_argument('--'+flag,type=Path,required=True)
    for flag in ('gpu','wisig-gpu'):
        release.add_argument('--'+flag,type=int,required=True)
    args = vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'publish':publish}[args.pop('command')](**args)


if __name__=='__main__':
    main()
