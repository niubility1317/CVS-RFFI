"""Choose a current-packet recovery using posterior support and stability."""

import argparse
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_learned_physical_gain as learned
from experiments.pamf_lora_main import shared_scratch_train as source
from experiments.pamf_lora_main import shared_warm_prior_gain as previous
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher


SEED = 2026113143
RUN = f'20261130-phase1-shared-posterior-risk-s{SEED}-r01'
MODULE = 'experiments.pamf_lora_main.shared_posterior_risk'
PANEL = base.ScreenPanel(RUN, 'posterior_risk', SEED+2, 'n210_3', 1000,
    exclude_wisig_runs=(*previous.PANEL.exclude_wisig_runs, previous.RETRY), wisig_rx='8-8', wisig_blind=7200,
    comparisons=('physical_subspace_proposal',))
POOL = {'lora': 2400, 'wisig': 12000}
STEPS, PROBE_RADIUS, SWITCH_MARGIN = 650, .075, .20
CHOICES, FEATURES = 4, 16
DRAW = (24, 24, 16)


def posterior_probe(wave, observed, action, variance):
    """Take a bounded adjoint step that reduces the observed residual."""
    residual = observed-action(wave)
    gradient = action.adjoint(residual)
    reference = packet_scale(wave)
    gradient_rms = packet_scale(gradient)
    direction = gradient/gradient_rms
    measured = action(direction)
    descent = (residual*measured.conj()).real.sum(-1, keepdim=True)
    line = (descent/measured.abs().square().sum(-1, keepdim=True).clamp_min(1e-20)).clamp_min(0)
    step = torch.minimum(line, PROBE_RADIUS*reference)
    after = residual-step*measured
    energy = residual.abs().square().mean(-1)
    improvement = (energy-after.abs().square().mean(-1))/energy.clamp_min(1e-12)
    features = torch.stack(((energy/variance.clamp_min(1e-8)).log1p(),
                            (gradient_rms/reference).flatten().log1p(), (step/reference).flatten(),
                            improvement, (packet_scale(wave-observed)/reference).flatten().log1p()), dim=-1)
    return wave+step*direction, features


def confidence_features(logits, probe_logits):
    """Gather support for each rule's unperturbed class, without class IDs as features."""
    probability = logits.softmax(-1)
    probe = probe_logits.softmax(-1)
    prediction = logits.argmax(-1)
    index = prediction[..., None]
    proposed = F.one_hot(prediction, num_classes=logits.shape[-1]).bool()
    confidence = probability.gather(-1, index).squeeze(-1)
    witness = probe.gather(-1, index).squeeze(-1)
    margin = confidence-probability.masked_fill(proposed, -1.).amax(-1)
    witness_margin = witness-probe.masked_fill(proposed, -1.).amax(-1)
    corroboration = probability.gather(2, prediction[:, None].expand(-1, CHOICES, -1))
    features = torch.stack((confidence, margin, witness, witness_margin,
                            (probe_logits.argmax(-1)==prediction).to(confidence.dtype),
                            corroboration.mean(1), corroboration[:, 1]), -1)
    return prediction, features


@torch.no_grad()
def observations(received, prepare, reader):
    anchor, observed, other, action, variance, scale = prepare(received)
    if scale is None:
        scale = torch.ones_like(anchor.real[:, :1])
    variance = variance.reshape(len(received), -1).mean(-1)
    fused = anchor+scale*base.gain_delta(observed, anchor/scale, other, action, variance)
    waves = (anchor, received, other*scale, fused)
    measured, trial, geometry = [], [], []
    for wave in waves:
        probe, features = posterior_probe(wave/scale, observed, action, variance)
        actual, witness = reader(torch.cat((wave, probe*scale))).split(len(received))
        measured.append(actual)
        trial.append(witness)
        geometry.append(features)
    predictions, confidence = confidence_features(torch.stack(measured, 1), torch.stack(trial, 1))
    roles = torch.eye(CHOICES, device=received.device).expand(len(received), -1, -1)
    features = torch.cat((confidence, torch.stack(geometry, 1), roles), -1)
    return torch.stack(waves, 1), predictions, features


class PosteriorRisk(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(FEATURES, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1))


def choose(risk, predictions):
    eligible = predictions != predictions[:, :1]
    options = risk.masked_fill(~eligible, -torch.inf)
    score, choice = options.max(-1)
    return torch.where(score > risk[:, 0]+SWITCH_MARGIN, choice, 0)


def pair_loss(risk, correct):
    target = correct.to(risk.dtype)
    classification = F.binary_cross_entropy_with_logits(risk, target)
    paired = correct[:, 1:] != correct[:, :1]
    direction = 2*target[:, 1:]-1.
    priority = 1.+.5*target[:, :1]
    ranking = F.softplus(-direction*(risk[:, 1:]-risk[:, :1])) * priority
    return classification+(ranking*paired).sum()/paired.sum().clamp_min(1)


def fixed_proof(dataset):
    return dict(status='SOURCE_FROZEN', run_id=RUN, dataset=dataset, architecture='PosteriorRisk',
                seed=SEED, simulation_seed=SEED+1, pool=POOL[dataset], steps=STEPS, batch=sum(DRAW),
                source='U_s', V_reads=0, TX_reads=0, target_reads=0, selection='fixed final update',
                teacher='W24 E104 default head' if dataset=='lora' else 'Tri-SIG-TIME SSL F0 default head',
                pseudo_threshold=learned.PSEUDO_MIN, probe_radius=PROBE_RADIUS, switch_margin=SWITCH_MARGIN)


def initialized(rt, dataset):
    packets, ids = source.source_data(rt, dataset)
    reader = source_teacher(rt, dataset)
    prepare = base.load_physics(Path(rt['project']), dataset)
    return packets, ids, reader, prepare


@torch.no_grad()
def replay(rt, dataset, packets, ids, prepare, reader):
    lora_code = Path(rt['release_root'])/'code' if dataset=='lora' and rt.get('fast_lora') else None
    clean, observed, scenes, positions = learned.source_views(packets, ids, dataset, count=POOL[dataset],
                                                             simulation_seed=SEED+1, lora_code=lora_code)
    print('POSTERIOR_SOURCE_READY', dataset, len(positions), flush=True)
    features, correct, good = [], [], []
    batch = base.ROWS[dataset][2]
    for start in range(0, len(positions), batch):
        where = slice(start, start+batch)
        confidence, pseudo = reader(as_complex(clean[where])).softmax(-1).max(-1)
        _, predicted, row = observations(as_complex(observed[where]), prepare, reader)
        features.append(row)
        correct.append(predicted==pseudo[:, None])
        good.append(confidence>=learned.PSEUDO_MIN)
    features, correct, good = (torch.cat(parts) for parts in (features, correct, good))
    if not torch.isfinite(features).all():
        raise FloatingPointError('Nonfinite posterior risk replay bank')
    clean_view = torch.tensor((scenes=='clean').tolist(), dtype=torch.bool, device=DEVICE)
    masked = good & ~clean_view
    groups = (masked & ~correct[:, 0] & correct[:, 1:].any(-1),
              masked & correct[:, 0] & ~correct[:, 1:].all(-1), good & clean_view)
    index = [group.nonzero().flatten() for group in groups]
    if any(len(values)==0 for values in index):
        raise ValueError('Expected both repairs and incorrect alternatives in source U')
    return features, correct, index, positions, int(good.sum())


def fit(rt, dataset):
    torch.manual_seed(SEED)
    packets, ids, reader, prepare = initialized(rt, dataset)
    model = PosteriorRisk().to(DEVICE)
    started = monotonic()
    received = as_complex(packets[np.asarray(ids[:2])])
    waves, decisions, x = observations(received, prepare, reader)
    with torch.no_grad():
        if x.shape!=(2, CHOICES, FEATURES) or not torch.isfinite(x).all() or not torch.equal(waves[:, 1], received):
            raise ValueError('Expected real finite frozen recovery and raw branch')
        if not torch.equal(reader(received).argmax(-1), decisions[:, 1]):
            raise ValueError('Combined probe batch did not preserve exact raw reader classes')
    print('POSTERIOR_REAL_SOURCE_SMOKE', dataset, 'PASS', flush=True)
    features, correct, groups, positions, accepted = replay(rt, dataset, packets, ids, prepare, reader)
    replay_seconds = monotonic()-started
    print('POSTERIOR_REPLAY_READY', dataset, list(map(len, groups)), flush=True)
    generator = torch.Generator(device=DEVICE).manual_seed(SEED+3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=3e-5)
    for step in range(1, STEPS+1):
        draw = torch.cat([group[torch.randint(len(group),(n,),device=DEVICE,generator=generator)]
                          for group,n in zip(groups,DRAW,strict=True)])
        loss = pair_loss(model(features[draw]).squeeze(-1), correct[draw])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss) or (step==1 and not bool(norm>0)):
            raise FloatingPointError('Expected finite nonzero classifier-guided risk update')
        optimizer.step()
        schedule.step()
        if step==1 or step%100==0 or step==STEPS:
            print('POSTERIOR_TRAIN', dataset, step, float(loss.detach()), flush=True)
    torch.cuda.synchronize()
    names = ('repairable_anchor_error','anchor_hit_with_wrong_alternative','clean')
    proof = dict(fixed_proof(dataset), params=sum(p.numel() for p in model.parameters()),
                 source_groups=dict(zip(names,map(len,groups),strict=True)),
                 sample_exposures={name:n*STEPS for name,n in zip(names,DRAW,strict=True)},
                 pseudo_accepted=accepted, replay_seconds=replay_seconds, seconds=monotonic()-started,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
    out = Path(rt['run_root'])/'source'/dataset
    out.mkdir(parents=True, exist_ok=False)
    with (out/'gain.pt').open('xb') as stream:
        torch.save(dict(weights=model.state_dict(),proof=proof),stream)
    with (out/'u_positions.npy').open('xb') as stream:
        np.save(stream,positions,allow_pickle=False)
    write(out/'fit.json',proof)


def predict(rt, dataset):
    root = Path(rt['run_root'])
    proofs = {ds:read(root/'source'/ds/'fit.json') for ds in base.ROWS}
    for ds, proof in proofs.items():
        if any(proof.get(key)!=value for key,value in fixed_proof(ds).items()):
            raise ValueError('Both independent source fits must be frozen')
    proof = proofs[dataset]
    model = PosteriorRisk().to(DEVICE).eval().requires_grad_(False)
    payload = torch.load(root/'source'/dataset/'gain.pt',map_location=DEVICE,weights_only=True)
    if payload['proof']!=proof:
        raise ValueError('Mismatched frozen risk model')
    model.load_state_dict(payload['weights'],strict=True)
    packets, ids, reader, prepare = initialized(rt,dataset)

    @torch.no_grad()
    def restore(received):
        waves, predictions, features = observations(received, prepare, reader)
        choice = choose(model(features).squeeze(-1), predictions)
        return waves[:, 3], waves[torch.arange(len(waves),device=waves.device),choice]

    lora_code = Path(rt['release_root'])/'code' if dataset=='lora' and rt.get('fast_lora') else None
    base.predict_on_panel(rt,dataset,PANEL,restore,reader,packets[np.asarray(ids[:2])],proof['params'],lora_code=lora_code)


def worker(runtime, dataset, phase):
    rt = read(runtime)
    if rt['run_id']!=RUN or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(rt['gpu_by_dataset'][dataset]):
        raise ValueError('Expected original run and assigned GPU')
    numerical_policy()
    (fit if phase=='fit' else predict)(rt,dataset)


def dispatch(runtime):
    learned.dispatch_pipeline(runtime,(RUN,),MODULE)


def publish(repo, output, context, ssh_config, gpu, wisig_gpu):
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
