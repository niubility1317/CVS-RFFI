"""Dataset-specific training contracts for the paired restoration comparison."""

from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from experiments.pamf_lora_main.paired_restoration_generic import generic_pair_views


DATA = {
    'lora': dict(seed=2026120301, per_group=768, batch=4),
    'wisig': dict(seed=2026120309, per_group=432, batch=24),
}
HOLDOUT = 32
STEPS = 4800


@dataclass(frozen=True)
class TrainingBudget:
    steps: int
    batch: int
    seed: int
    learning_rate: float


def check_training_predecessors(method, dataset, predecessors):
    if dataset not in ('lora', 'wisig'):
        raise ValueError('Expected a registered dataset')
    if method not in ('dura', 'physical', 'gain', 'fusion'):
        raise ValueError('Expected a registered restoration method')
    if method == 'fusion':
        if set(predecessors) != {'physical', 'gain'}:
            raise ValueError('Fusion requires both newly trained branches')
        if any(proof.get('dataset') != dataset for proof in predecessors.values()):
            raise ValueError('The branch dataset must match the fusion dataset')


def matching_source_loss(waves, restored, teacher, reference):
    """Keep both paired views close to their clean waveform and teacher distribution."""
    clean, left, right = waves
    out_clean, out_left, out_right = restored
    soft = reference.detach().softmax(-1)
    logits = teacher(torch.cat((out_left, out_right))).unflatten(0, (2, len(clean)))
    classification = -(soft.unsqueeze(0) * logits.log_softmax(-1)).sum(-1).mean()
    energy = clean.abs().square().mean(-1).clamp_min(1.e-8)
    fidelity = torch.stack([(out - clean).abs().square().mean(-1) / energy
                            for out in (out_left, out_right)]).mean()
    clean_keep = ((out_clean - clean).abs().square().mean(-1) / energy).mean()
    return classification + .25 * fidelity + .5 * clean_keep


def dura_windows(model, waves):
    """Apply a two-stage R69 model to consecutive 256-sample IQ windows."""
    from experiments.pamf_restoration.models import complex_iq, pair
    from torch.utils.checkpoint import checkpoint

    if waves.ndim != 2 or waves.shape[1] % 256:
        raise ValueError('DURA input must contain complete 256-sample windows')
    scale = waves.abs().square().mean(-1, keepdim=True).clamp_min(1.e-12).sqrt()
    windows = (waves / scale).reshape(-1, 256)
    features = pair(windows)
    if torch.is_grad_enabled():
        result = checkpoint(model, features, use_reentrant=False)
    else:
        result = model(features)
    return complex_iq(result).reshape_as(waves) * scale


def train_branch(model, method, waves, reference, teacher, training_rows, budget):
    """Refit the physical priors or the packet real-gain head independently."""
    if method not in ('dura', 'physical', 'gain'):
        raise ValueError('Expected a standalone branch')
    model.eval().requires_grad_(False)
    selected = model if method == 'dura' else (model.physical.priors if method == 'physical' else model.packet.gain)
    selected.requires_grad_(True)
    optimizer = torch.optim.AdamW(selected.parameters(), lr=budget.learning_rate, weight_decay=.01)
    generator = torch.Generator(device='cpu').manual_seed(budget.seed)
    n = len(training_rows)
    schedule = torch.cat([torch.randperm(n, generator=generator)
                          for _ in range((budget.steps * budget.batch + n - 1) // n)])
    schedule = schedule[:budget.steps * budget.batch].reshape(budget.steps, budget.batch)
    device = next(model.parameters()).device
    for step, sample in enumerate(schedule, start=1):
        rows = training_rows[sample]
        chosen = tuple(view.index_select(0, rows).to(device) for view in waves)
        ref = reference.index_select(0, rows).to(device)
        clean, left, right = chosen
        batch = torch.cat((clean, left, right))
        output = (dura_windows(model, batch) if method == 'dura' else
                  model.physical(batch)[0] if method == 'physical' else model.packet(batch)[0])
        out_clean, out_left, out_right = output.chunk(3)
        optimizer.zero_grad(set_to_none=True)
        loss = matching_source_loss(chosen, (out_clean, out_left, out_right), teacher, ref)
        if not bool(loss.isfinite()):
            raise FloatingPointError('Nonfinite source loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(selected.parameters(), 1., error_if_nonfinite=True)
        if step == 1 and not bool(norm > 0):
            raise ValueError('The selected source branch has no training gradient')
        optimizer.step()
        if step == 1 or step % 100 == 0:
            print('PAIRED_SOURCE_STEP', method, step, float(loss.detach()), flush=True)
    return selected.state_dict()


def bind_source(runtime, dataset):
    """Build the two native parents directly from same-dataset source checkpoints."""
    import experiments
    from experiments import pamf_lora_main
    from experiments.pamf_lora_main import dura_real_gain_unified_branch_refit as base

    # Archived loaders insert paths; namespace packages expose a non-list path.
    experiments.__path__ = list(experiments.__path__)
    pamf_lora_main.__path__ = list(pamf_lora_main.__path__)
    rt = dict(runtime, dataset=dataset)
    original = base.upstream(rt)
    source, ids, _ = original.joint.window_screen.source_with_spawn_path(rt, dataset)
    teacher = original.joint.source_teacher(rt, dataset)
    model = original.parent.UnifiedInheritedFusion().to(base.DEVICE)
    sample = original.joint.source_io.packet_arrays(source, np.asarray(ids)[:2], dataset)
    sample = original.joint.as_complex(np.array(sample, copy=True))
    lineage = original.parent.initialize(model, rt, dataset, source, ids, sample)
    return rt, original, source, np.asarray(ids), model, teacher, lineage


def prepare_source(runtime, dataset, output):
    """Render matched generic source-only views and clean teacher distributions once."""
    from experiments.cric_dura_comparison.bootstrap import numerical_policy
    numerical_policy()
    rt, original, source, allowed, model, teacher, lineage = bind_source(runtime, dataset)
    from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage as coverage
    domains, names = coverage.source_domains(rt, source)
    options = DATA[dataset]
    rng = np.random.default_rng(options['seed'])
    groups = []
    for domain in range(len(names)):
        pool = allowed[domains[allowed] == domain]
        groups.append(rng.choice(pool, options['per_group'], replace=False))
    rows = np.stack(groups).reshape(-1)
    if len(set(rows.tolist())) != len(rows):
        raise ValueError('Source physical packets must be unique')
    generator = torch.Generator(device='cuda').manual_seed(options['seed'] + 1)
    clean, left, right, reference = [], [], [], []
    batch = 16 if dataset == 'lora' else 128
    with torch.no_grad():
        for indices in np.array_split(rows, (len(rows) + batch - 1) // batch):
            raw = original.joint.source_io.packet_arrays(source, indices, dataset)
            raw = original.joint.as_complex(np.array(raw, copy=True))
            c, a, b = generic_pair_views(raw, generator)
            clean.append(c.cpu()); left.append(a.cpu()); right.append(b.cpu())
            reference.append(teacher(c).cpu())
    result = dict(dataset=dataset, source_rows=rows.tolist(), groups=list(map(str, names)),
                  per_group=options['per_group'], holdout=HOLDOUT, lineage=lineage,
                  clean=torch.cat(clean), left=torch.cat(left), right=torch.cat(right),
                  reference=torch.cat(reference), source_tx_reads=0, target_reads=0,
                  perturbation='generic_source_pair', seed=options['seed'])
    if not all(bool(result[k].isfinite().all()) for k in ('clean', 'left', 'right', 'reference')):
        raise FloatingPointError('Nonfinite source-only cache')
    with Path(output).open('xb') as stream:
        torch.save(result, stream)
    print('PAIRED_GENERIC_SOURCE_FROZEN', dataset, len(rows), flush=True)


def source_training_indices(cache):
    per, reserve = cache['per_group'], cache['holdout']
    return torch.tensor([group * per + i for group in range(len(cache['groups']))
                         for i in range(per - reserve)], dtype=torch.long)


def fit_standalone(runtime, dataset, method, cache_path, output):
    from experiments.cric_dura_comparison.bootstrap import numerical_policy

    numerical_policy()
    _, _, _, _, model, teacher, lineage = bind_source(runtime, dataset)
    if method == 'dura':
        from experiments.cric_dura_comparison.g_lineage import skeleton
        torch.manual_seed(DATA[dataset]['seed'])
        model = skeleton('r69').to('cuda')
        lineage = {'initialization': 'random same-dataset R69 structure; no borrowed restoration weights',
                   'window': 256}
    cache = torch.load(cache_path, map_location='cpu', weights_only=True)
    if cache['dataset'] != dataset or cache['perturbation'] != 'generic_source_pair':
        raise ValueError('The source cache must match this dataset and generic training')
    check_training_predecessors(method, dataset, {})
    budget = TrainingBudget(STEPS, DATA[dataset]['batch'], DATA[dataset]['seed'], .00065)
    waves = (cache['clean'], cache['left'], cache['right'])
    torch.cuda.reset_peak_memory_stats()
    started = monotonic()
    weights = train_branch(model, method, waves, cache['reference'], teacher,
                           source_training_indices(cache), budget)
    torch.cuda.synchronize()
    proof = dict(status='FIT_FROZEN', dataset=dataset, method=method, steps=budget.steps, batch=budget.batch,
                 seed=budget.seed, source_rows=len(cache['source_rows']),
                 fit_rows=len(source_training_indices(cache)), source_tx_reads=0,
                 target_reads=0, perturbation=cache['perturbation'], lineage=lineage,
                 trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                 elapsed_seconds=monotonic()-started, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    with Path(output).open('xb') as stream:
        torch.save(dict(proof=proof, weights=weights), stream)
    print('PAIRED_STANDALONE_FROZEN', dataset, method, flush=True)


def fit_fusion(runtime, dataset, cache_path, physical_path, gain_path, output):
    from experiments.cric_dura_comparison.bootstrap import numerical_policy
    numerical_policy()
    rt, _, _, allowed, source, teacher, _ = bind_source(runtime, dataset)
    from experiments.pamf_lora_main import dura_real_gain_relative_map_run as pilot
    from experiments.pamf_lora_main.dura_real_gain_observation_increment import TRUST_BUFFERS
    from experiments.pamf_lora_main.dura_real_gain_relative_map import RelativeMapRecovery
    from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
    cache = torch.load(cache_path, map_location='cpu', weights_only=True)
    if cache['dataset'] != dataset or cache['perturbation'] != 'generic_source_pair':
        raise ValueError('The source cache must match this dataset and generic training')
    parents = {name: torch.load(path, map_location='cpu', weights_only=True)
               for name, path in (('physical', physical_path), ('gain', gain_path))}
    check_training_predecessors('fusion', dataset, {name: v['proof'] for name, v in parents.items()})
    for name in parents:
        if parents[name]['proof'].get('method') != name:
            raise ValueError('The frozen branch method identity differs')
    source.physical.priors.load_state_dict(parents['physical']['weights'], strict=True)
    source.packet.gain.load_state_dict(parents['gain']['weights'], strict=True)
    source.requires_grad_(False).eval()
    anchor = 'real_gain' if dataset == 'lora' else 'posterior'
    trusted = TrustedStageRecovery(source, anchor).to('cuda').eval()
    per = cache['per_group']
    # Use only source-fit packets, arranged by group as expected by the calibrator.
    selection = torch.tensor([g * per + i for g in range(len(cache['groups']))
                              for i in range(64)], dtype=torch.long)
    calibration = [cache[k].index_select(0, selection).to('cuda') for k in ('clean', 'left', 'right')]
    trusted.calibrate(*calibration, per_group=64, smoke=False)
    del calibration
    torch.manual_seed(DATA[dataset]['seed'])
    model = RelativeMapRecovery(trusted).to('cuda').eval()
    output = Path(output)
    output.mkdir(exist_ok=False)
    with (output / 'gate.pt').open('xb') as stream:
        torch.save({key: getattr(trusted, key).detach().cpu() for key in TRUST_BUFFERS}, stream)

    def loader(_rt, side, _allowed, _teacher, device, _rng, *, before_render, per_group, reserve):
        if side != dataset or per_group != per or reserve != cache['holdout']:
            raise ValueError('Source pair budget differs from the frozen generic cache')
        views = tuple(cache[k].to(device) for k in ('left', 'right', 'clean'))
        references = cache['reference'].to(device)
        before_render(views[0], references)
        groups = len(cache['groups'])
        training = np.stack([g * per + np.arange(per - reserve) for g in range(groups)])
        held = np.concatenate([g * per + np.arange(per - reserve, per) for g in range(groups)])
        return views, references, training, held

    options = DATA[dataset]
    budget = pilot.core.SourceBudget(options['seed'], STEPS, options['batch'], per, HOLDOUT, .00065)
    rt = dict(rt, run_root=str(output))
    torch.manual_seed(budget.seed)
    pilot.core.fit(rt, output, model, trusted, teacher, allowed, budget=budget,
                   source_objective=pilot.phase_objective, extra_loss=pilot.difficult_pair_loss,
                   fit_contract=lambda side: dict(dataset=side, method='fusion', source_only=True,
                       target_read=False, source_tx_truth=0, seed=budget.seed, steps=budget.steps,
                       perturbation='generic_source_pair', parents=['physical', 'gain']),
                   source_group_names=cache['groups'], cache_on_cpu=dataset == 'lora',
                   smoke_atol=3.e-6, smoke_check=pilot.source_smoke, source_pair_loader=loader)
    print('PAIRED_FUSION_FROZEN', dataset, flush=True)
