"""Estimate net repair probability for each actual DURA/real-gain replacement."""

import argparse
import math
import os
from pathlib import Path
from statistics import median
from time import monotonic, perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_learned_physical_gain as learned
from experiments.pamf_lora_main import shared_posterior_risk as previous
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex


SEED = 2026120101
RUN = f'20261201-phase1-shared-paired-regret-s{SEED}-r01'
MODULE = 'experiments.pamf_lora_main.shared_paired_regret'
PANEL = base.ScreenPanel(RUN, 'paired_regret', SEED+2, 'rtl_2', 1000,
    exclude_wisig_runs=(*previous.PANEL.exclude_wisig_runs, previous.RUN), wisig_rx='8-8', wisig_blind=7200,
    comparisons=('physical_subspace_proposal', 'uncalibrated_regret'))
POOL = {'lora': 5200, 'wisig': 18000}
STEPS, BATCH = 500, 128
THRESHOLDS = (0., .025, .05, .10, .15, .2, .3, .4, .6, .8, 1.)


class PairedRegret(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(2*previous.FEATURES, 64), nn.SiLU(),
                         nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 3))

    def forward(self, features):
        alternatives = features[:, 1:]
        return super().forward(torch.cat((alternatives, alternatives-features[:, :1]), dim=-1))


def paired_loss(logits, correct, different):
    """0 is no change in correctness, 1 is a repair, 2 is a harm."""
    repair = correct[:, 1:] & ~correct[:, :1]
    harm = ~correct[:, 1:] & correct[:, :1]
    outcome = repair.long() + 2*harm.long()
    loss = F.cross_entropy(logits.flatten(0, 1), outcome.flatten(), reduction='none').reshape_as(outcome)
    return ((loss*different).sum(-1)/different.sum(-1).clamp_min(1)).mean()


def advantage(logits):
    probability = logits.softmax(-1)
    return probability[..., 1]-probability[..., 2]


def choose(risk, different, threshold):
    best, choice = risk.masked_fill(~different, -torch.inf).max(-1)
    return torch.where(best > threshold, choice+1, 0)


def calibrate(risk, different, correct, clean, urban):
    if (not clean.any() or not urban.any() or not (~(clean|urban)).any() or (clean&urban).any()):
        raise ValueError('Calibration requires clean, low urban and other source views')
    rows = []
    for threshold in THRESHOLDS:
        pick = choose(risk, different, threshold)
        gain = correct.gather(1, pick[:, None]).flatten().int()-correct[:, 0].int()
        clean_net = int(gain[clean].sum())
        urban_net = int(gain[urban].sum())
        other_net = int(gain[~(clean|urban)].sum())
        discordant = int(gain[urban].abs().sum())
        # Penalize uncertain sparse source improvements by one paired standard error.
        score = urban_net-math.sqrt(max(0., discordant-urban_net**2/int(urban.sum())))
        rows.append(dict(threshold=threshold, clean_net=clean_net, urban_net=urban_net,
                         other_net=other_net, urban_discordant=discordant, score=score,
                         replacements=int(pick.ne(0).sum())))
    valid = [row for row in rows if row['clean_net']>=0 and row['other_net']>=0 and row['score']>0.]
    best = max(valid, key=lambda row: (row['score'], row['threshold'])) if valid else rows[-1]
    return best['threshold'], rows


@torch.no_grad()
def replay(rt, dataset, packets, ids, reader, prepare):
    lora_code = Path(rt['release_root'])/'code' if dataset=='lora' and rt.get('fast_lora') else None
    clean, observed, scenes, positions = learned.source_views(packets, ids, dataset, count=POOL[dataset],
                                                             simulation_seed=SEED+1, lora_code=lora_code)
    print('REGRET_SOURCE_READY', dataset, len(positions), flush=True)
    features, hits, accepted, masks = [], [], [], []
    batch = base.ROWS[dataset][2]
    for start in range(0, len(positions), batch):
        part = slice(start, start+batch)
        confidence, label = reader(as_complex(clean[part])).softmax(-1).max(-1)
        _, prediction, values = previous.observations(as_complex(observed[part]), prepare, reader)
        features.append(values)
        hits.append(prediction==label[:, None])
        accepted.append(confidence>=learned.PSEUDO_MIN)
        masks.append(prediction[:, 1:]!=prediction[:, :1])
    features, hits, accepted, masks = (torch.cat(parts) for parts in (features, hits, accepted, masks))
    if not torch.isfinite(features).all():
        raise FloatingPointError('Nonfinite paired source replay')
    return features, hits, accepted, masks, scenes, positions


def fixed_proof(dataset):
    return dict(status='SOURCE_FROZEN', run_id=RUN, dataset=dataset, architecture='PairedRegret', seed=SEED,
                simulation_seed=SEED+1, steps=STEPS, pool=POOL[dataset], batch=BATCH, V_reads=0, TX_reads=0,
                target_reads=0, source='U_s', teacher='W24 E104 default head' if dataset=='lora' else 'Tri-SIG-TIME SSL F0 default head',
                pseudo_threshold=learned.PSEUDO_MIN, probe_radius=previous.PROBE_RADIUS,
                selection='fixed final update, source U held-out decision calibration')


def fit(rt, dataset):
    torch.manual_seed(SEED)
    packets, ids, reader, prepare = previous.initialized(rt, dataset)
    model = PairedRegret().to(DEVICE)
    started = monotonic()
    received = as_complex(packets[np.asarray(ids[:2])])
    waves, decisions, features = previous.observations(received, prepare, reader)
    if (features.shape!=(2, previous.CHOICES, previous.FEATURES) or not torch.isfinite(features).all()
            or not torch.equal(waves[:, 1], received) or
            not torch.equal(reader(received).argmax(-1), decisions[:, 1])):
        raise ValueError('Expected real matching current-packet geometry and frozen default head')
    print('REGRET_REAL_SOURCE_SMOKE', dataset, 'PASS', flush=True)
    x, hits, accepted, masks, scenes, positions = replay(rt, dataset, packets, ids, reader, prepare)
    replay_seconds = monotonic()-started
    split = np.random.default_rng(SEED+3).permutation(len(positions))
    held = np.zeros(len(positions), dtype=bool)
    held[split[:len(held)//4]] = True
    hold = torch.tensor(held.tolist(), dtype=torch.bool, device=DEVICE)
    fit_rows = (accepted & ~hold & masks.any(-1)).nonzero().flatten()
    cal_rows = (accepted & hold).nonzero().flatten()
    if len(fit_rows) < BATCH:
        raise ValueError('Insufficient natural source disagreements to train')
    print('REGRET_REPLAY_READY', dataset, len(fit_rows), len(cal_rows), flush=True)
    gen = torch.Generator(device=DEVICE).manual_seed(SEED+4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=3e-5)
    for step in range(1, STEPS+1):
        sampled = fit_rows[torch.randint(len(fit_rows), (BATCH,), device=DEVICE, generator=gen)]
        loss = paired_loss(model(x[sampled]), hits[sampled], masks[sampled])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss) or (step==1 and not bool(gradient > 0)):
            raise FloatingPointError('Expected finite nonzero paired-risk training update')
        optimizer.step()
        scheduler.step()
        if step==1 or step%100==0:
            print('REGRET_TRAIN', dataset, step, float(loss.detach()), flush=True)
    with torch.no_grad():
        clean = torch.tensor((scenes=='clean').tolist(), device=DEVICE)
        urban = torch.tensor((scenes=='practical_low_urban').tolist(), device=DEVICE)
        threshold, rows = calibrate(advantage(model(x[cal_rows])), masks[cal_rows], hits[cal_rows],
                                    clean[cal_rows], urban[cal_rows])
        fit_hits, fit_mask = hits[fit_rows], masks[fit_rows]
        repairs = int((fit_mask & fit_hits[:, 1:] & ~fit_hits[:, :1]).sum())
        harms = int((fit_mask & ~fit_hits[:, 1:] & fit_hits[:, :1]).sum())
    print('REGRET_SOURCE_CALIBRATED', dataset, threshold, flush=True)
    torch.cuda.synchronize()
    proof = dict(fixed_proof(dataset), threshold=threshold, source_calibration=rows,
                 fit_physical_positions=len(fit_rows), calibration_physical_positions=len(cal_rows),
                 accepted_pseudo_positions=int(accepted.sum()), fit_repair_pairs=repairs, fit_harm_pairs=harms,
                 fit_pair_count=int(fit_mask.sum()), params=sum(p.numel() for p in model.parameters()),
                 seconds=monotonic()-started, replay_seconds=replay_seconds, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    dest = Path(rt['run_root'])/'source'/dataset
    dest.mkdir(parents=True, exist_ok=False)
    with (dest/'gain.pt').open('xb') as stream:
        torch.save(dict(weights=model.state_dict(), proof=proof), stream)
    with (dest/'u_positions.npy').open('xb') as stream:
        np.save(stream, positions, allow_pickle=False)
    with (dest/'source_replay.npz').open('xb') as stream:
        np.savez_compressed(stream, features=np.array(x.cpu().tolist(), dtype=np.float32),
            correct=hits.cpu().tolist(), accepted=accepted.cpu().tolist(), different=masks.cpu().tolist(),
            scenes=scenes, held=held)
    write(dest/'fit.json', proof)


def measure(reader, restore, source_packets, root):
    times = []
    with torch.no_grad():
        for i in range(28):
            packet = as_complex(source_packets[i%2:i%2+1])
            torch.cuda.synchronize()
            start = perf_counter()
            decision = reader(restore(packet)[-1]).argmax(-1)
            torch.cuda.synchronize()
            if decision.shape!=(1,):
                raise ValueError('Expected one actual classification during batch-one timing')
            if i>=8:
                times.append((perf_counter()-start)*1000)
    write(root, dict(batch=1, source_only=True, warmups=8, trials=len(times), device=torch.cuda.get_device_name(),
                    median_ms=median(times), p95_ms=float(np.quantile(times,.95)),
                    scope='actual recovery and final frozen head, CUDA-synchronized, source tensors staged before timing'))


def predict(rt, dataset):
    root = Path(rt['run_root'])
    proofs = {ds:read(root/'source'/ds/'fit.json') for ds in base.ROWS}
    for ds, proof in proofs.items():
        if any(proof.get(k)!=v for k,v in fixed_proof(ds).items()) or proof.get('threshold') not in THRESHOLDS:
            raise ValueError('Expected both source-only fits and legal calibration')
    proof = proofs[dataset]
    model = PairedRegret().to(DEVICE).eval().requires_grad_(False)
    saved = torch.load(root/'source'/dataset/'gain.pt', map_location=DEVICE, weights_only=True)
    if saved['proof']!=proof:
        raise ValueError('Wrong frozen paired risk checkpoint')
    model.load_state_dict(saved['weights'], strict=True)
    packets, ids, reader, prepare = previous.initialized(rt,dataset)

    @torch.no_grad()
    def restore(received):
        waves, predictions, x = previous.observations(received, prepare, reader)
        different = predictions[:, 1:]!=predictions[:, :1]
        risk = advantage(model(x))
        index = torch.arange(len(waves), device=waves.device)
        uncalibrated = waves[index, choose(risk, different, 0.)]
        final = waves[index, choose(risk, different, proof['threshold'])]
        return waves[:, 3], uncalibrated, final

    start = packets[np.asarray(ids[:2])]
    measure(reader, restore, start, root/'source'/dataset/'b1.json')
    lora_code = Path(rt['release_root'])/'code' if dataset=='lora' and rt.get('fast_lora') else None
    base.predict_on_panel(rt,dataset,PANEL,restore,reader,start,proof['params'],lora_code=lora_code)


def worker(runtime, dataset, phase):
    rt = read(runtime)
    if rt['run_id']!=RUN or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(rt['gpu_by_dataset'][dataset]):
        raise ValueError('Expected the registered run and GPU')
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
