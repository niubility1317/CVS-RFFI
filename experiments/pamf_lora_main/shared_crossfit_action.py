"""Refit DURA's complex channel action from leave-one-block spectral residuals."""

import argparse
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_learned_physical_gain as learned
from experiments.pamf_lora_main import shared_scratch_train as source
from experiments.pamf_lora_main import shared_spectral_precision as prior_screen
from experiments.pamf_lora_main import shared_warm_prior_gain as r17
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.shared_paired_regret import measure
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main.shared_spectral_retention import margin


SEED = 2026120143
RUN = f'20261201-phase1-shared-crossfit-action-s{SEED}-r01'
MODULE = 'experiments.pamf_lora_main.shared_crossfit_action'
PANEL = base.ScreenPanel(RUN, 'crossfit_action', SEED+2, 'rtl_4', 1000,
    exclude_wisig_runs=(*prior_screen.PANEL.exclude_wisig_runs, prior_screen.RUN),
    wisig_rx='8-8', wisig_blind=7200, comparisons=('first_stage_increment',))
BLOCKS, STEPS, CAP = 8, 300, .25
BATCH = {'lora': 4, 'wisig': 16}


def block_spectrum(wave):
    return torch.fft.fft(wave.unflatten(-1, (BLOCKS, -1)), norm='ortho')


def leave_one_transfer(predicted, observed, variance):
    """Fit each block's residual response from the seven other blocks."""
    prediction = block_spectrum(predicted)
    error = block_spectrum(observed-predicted)
    products = prediction.conj()*error

    def heldout(values):
        return values.sum(1, keepdim=True)-values

    product = heldout(products)
    energy = heldout(prediction.abs().square()).clamp_min(0)
    residual = heldout(error.abs().square()).clamp_min(0)
    unresolved = heldout(products.abs()).clamp_min(0)
    regularization = 4*variance[:, None, None]+.05*energy.mean(-1, keepdim=True)
    response = product/(energy+regularization).clamp_min(1e-8)
    response = response*(.5/response.abs().clamp_min(1e-8)).clamp_max(1)
    coherence = (product.abs()/unresolved.clamp_min(1e-8)).clamp(0, 1)
    normalization = heldout((prediction+error).abs().square()).mean(-1, keepdim=True).clamp_min(1e-8)/(BLOCKS-1)
    return response, ((energy/normalization).log1p(), (residual/normalization).log1p(),
                      coherence, response.real, response.imag)


class BlockAction:
    """Compose a complex block diagonal response with the actual real-linear action."""

    def __init__(self, action, increment):
        self.action = action
        self.increment = increment

    def __call__(self, waveform):
        measured = self.action(waveform)
        update = torch.fft.ifft(self.increment*block_spectrum(measured), norm='ortho').flatten(-2)
        return measured+update

    def adjoint(self, waveform):
        update = torch.fft.ifft(self.increment.conj()*block_spectrum(waveform), norm='ortho').flatten(-2)
        return self.action.adjoint(waveform+update)


def transport(anchor, scale, difference):
    delta = scale*difference
    trust = (CAP*packet_scale(anchor)/packet_scale(delta)).clamp_max(1)
    return anchor+trust*delta


class ActionGain(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = nn.Sequential(
            nn.Conv1d(6, 24, 3, padding=1, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(24, 16, 3, padding=1, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(16, 1, 1),
        )
        nn.init.zeros_(self.gain[-1].weight)
        nn.init.zeros_(self.gain[-1].bias)

    def forward(self, cores, anchor, observed, scale, coarse, warm, original, variance,
                response, features, action):
        coefficient = self.gain(features.flatten(0, 1)).tanh()
        adjusted = BlockAction(action, coefficient.reshape_as(response)*response)
        first = r17.stage(cores[0], observed, coarse, coarse, variance, adjusted)
        second = r17.stage(cores[1], observed, coarse, first, variance, adjusted)
        final = r17.stage(cores[2], observed, coarse, second, variance, adjusted)
        return transport(anchor, scale, first-warm), transport(anchor, scale, final-original), adjusted


@torch.no_grad()
def encode(received, prepare):
    anchor, observed, scale, coarse, warm, original, real, variance, action = prepare(received)
    reference = anchor/scale
    response, features = leave_one_transfer(action(reference), observed, variance)
    aligned_real = real*learned.phase_to(real, original)
    disagreement = block_spectrum(aligned_real-original).abs().square()
    power = packet_scale(observed).square().unsqueeze(-1)
    features = torch.stack((*features, (disagreement/power).log1p()), dim=2).clamp(-8, 8)
    return anchor, observed, scale, coarse, warm, original, variance, response, features, action


def fixed_proof(dataset):
    return dict(status='SOURCE_FROZEN', run_id=RUN, dataset=dataset, seed=SEED, steps=STEPS,
                batch=BATCH[dataset], source_pool=prior_screen.POOL[dataset], source_simulation_seed=prior_screen.SEED+1,
                native_length=prior_screen.NATIVE_LENGTH[dataset], source='U_s', target_reads=0, V_reads=0, TX_reads=0,
                initialization='unit learned correction of the same R17 forward/adjoint',
                teacher='W24 E104' if dataset=='lora' else 'Tri-SIG-TIME SSL F0 default head',
                anchor='same-contract native real gain' if dataset=='lora' else 'source-selected original R17',
                pseudo_threshold=learned.PSEUDO_MIN, selection='fixed final update')


@torch.no_grad()
def replay(packets, ids, dataset, prepare, reader):
    clean, received, clean_mask, positions = prior_screen.source_views(packets, ids, dataset)
    banks = None
    for start in range(0, len(clean), base.ROWS[dataset][2]):
        part = slice(start, start+base.ROWS[dataset][2])
        *terms, action = encode(as_complex(received[part]), prepare)
        target = as_complex(clean[part])
        confidence, label = reader(target).softmax(-1).max(-1)
        clean_view = torch.tensor(clean_mask[part].tolist(), dtype=torch.bool, device=DEVICE)
        values = (*terms, action.kernel, action.main, action.image, target, label,
                  confidence>=learned.PSEUDO_MIN, margin(reader(terms[0]), label), clean_view)
        if banks is None:
            banks = tuple(t.new_empty((len(clean),*t.shape[1:])) for t in values)
        for bank, value in zip(banks, values, strict=True):
            bank[part].copy_(value)
    if not all(torch.isfinite(bank).all() for bank in banks):
        raise FloatingPointError('Nonfinite source action training observations')
    accepted, baseline, clean_view = banks[-3:]
    masks = (accepted & (baseline<=0) & ~clean_view, accepted & (baseline>0) & ~clean_view, clean_view)
    groups = tuple(mask.nonzero().flatten() for mask in masks)
    if any(len(group)==0 for group in groups):
        raise ValueError('Expected source repair, retention, and clean groups')
    return banks, groups, positions


def bind(rt, dataset):
    packets, ids = source.source_data(rt, dataset)
    reader = source_teacher(rt, dataset)
    cores, prepare, _ = r17.load_backbone(Path(rt['project']), dataset)
    return packets, ids, reader, cores, prepare


def fit(rt, dataset):
    started = monotonic()
    root = Path(rt['run_root'])
    torch.manual_seed(SEED)
    packets, ids, reader, cores, prepare = bind(rt, dataset)
    model = ActionGain().to(DEVICE)
    with torch.no_grad():
        probe = as_complex(packets[np.asarray(ids[:2])])
        *terms, action = encode(probe, prepare)
        cached_action = Action(action.kernel, action.main, action.image)
        torch.testing.assert_close(cached_action(terms[1]), action(terms[1]), atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(cached_action.adjoint(terms[1]), action.adjoint(terms[1]), atol=2e-6, rtol=2e-6)
        for restore in model(cores, *terms, cached_action)[:2]:
            torch.testing.assert_close(restore, terms[0], atol=2e-6, rtol=2e-6)
            if restore.shape!=(2, prior_screen.NATIVE_LENGTH[dataset]) or not torch.isfinite(reader(restore)).all():
                raise ValueError('Expected native source waveform and finite default-head logits')
    print('CROSSFIT_ACTION_SOURCE_SMOKE', dataset, 'PASS', flush=True)
    banks, groups, positions = replay(packets, ids, dataset, prepare, reader)
    print('CROSSFIT_ACTION_SOURCE_REPLAY', dataset, [len(group) for group in groups], flush=True)
    random = torch.Generator(device=DEVICE).manual_seed(SEED+3)
    batch = BATCH[dataset]
    per_group = (batch//2,batch//4,batch//4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=3e-5)
    for step in range(1, STEPS+1):
        chosen = torch.cat([group[torch.randint(len(group), (n,), device=DEVICE, generator=random)]
                            for group,n in zip(groups, per_group, strict=True)])
        *terms, kernel, main, image, reference, label, accepted, baseline, clean_view = (b[chosen] for b in banks)
        _, restored, action = model(cores, *terms, Action(kernel,main,image))
        anchor, observed, scale = terms[:3]
        known = reference*learned.phase_to(reference,anchor)/scale
        observe_loss = ((observed-action(known)).abs().square().mean(-1)/packet_scale(observed).flatten().square()).mean()
        loss = learned.fidelity_loss(reader,restored,anchor,reference,label,accepted,baseline,clean_view)+.1*observe_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss) or (step==1 and not bool(norm>0)):
            raise FloatingPointError('Expected a finite, nonzero first cross-fit action update')
        optimizer.step()
        scheduler.step()
        if step==1 or step%50==0:
            print('CROSSFIT_ACTION_TRAIN', dataset, step, float(loss.detach()), flush=True)
    torch.cuda.synchronize()
    result = fixed_proof(dataset)
    result.update(params=sum(p.numel() for p in model.parameters()), seconds=monotonic()-started,
                  peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                  source_strata=[len(group) for group in groups], pseudo_labels=int(banks[-3].sum()),
                  teacher_forward_samples=2*len(positions)+batch*STEPS+4)
    out = root/'source'/dataset
    out.mkdir(parents=True, exist_ok=False)
    with (out/'source_positions.npy').open('xb') as stream:
        np.save(stream,positions,allow_pickle=False)
    torch.save(dict(proof=result,weights=model.state_dict()),out/'gain.pt')
    write(out/'fit.json',result)


def predict(rt, dataset):
    root = Path(rt['run_root'])
    for name in base.ROWS:
        proof = read(root/'source'/name/'fit.json')
        if any(proof.get(k)!=v for k,v in fixed_proof(name).items()):
            raise ValueError('Expected both source fits before cross-fit prediction')
    folder = root/'source'/dataset
    proof = read(folder/'fit.json')
    saved = torch.load(folder/'gain.pt', map_location=DEVICE, weights_only=True)
    if saved['proof']!=proof:
        raise ValueError('Unexpected frozen cross-fit action weights')
    model = ActionGain().to(DEVICE).eval().requires_grad_(False)
    model.load_state_dict(saved['weights'], strict=True)
    packets, ids, reader, cores, prepare = bind(rt,dataset)

    @torch.no_grad()
    def restore(received):
        return model(cores,*encode(received,prepare))[:2]

    probe = packets[np.asarray(ids[:2])]
    measure(reader, restore, probe, folder/'b1.json')
    code = Path(rt['release_root'])/'code' if dataset=='lora' and rt.get('fast_lora') else None
    base.predict_on_panel(rt,dataset,PANEL,restore,reader,probe,proof['params'],lora_code=code)


def worker(runtime, dataset, phase):
    rt = read(runtime)
    if rt['run_id']!=RUN or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(rt['gpu_by_dataset'][dataset]):
        raise ValueError('Expected the registered cross-fit run and GPU')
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
    work = sub.add_parser('worker')
    work.add_argument('runtime',type=Path)
    work.add_argument('dataset',choices=tuple(base.ROWS))
    work.add_argument('phase',choices=('fit','predict'))
    launch = sub.add_parser('publish')
    for option in ('repo','output','context','ssh-config'):
        launch.add_argument('--'+option,type=Path,required=True)
    for option in ('gpu','wisig-gpu'):
        launch.add_argument('--'+option,type=int,required=True)
    args = vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'publish':publish}[args.pop('command')](**args)


if __name__=='__main__':
    main()
