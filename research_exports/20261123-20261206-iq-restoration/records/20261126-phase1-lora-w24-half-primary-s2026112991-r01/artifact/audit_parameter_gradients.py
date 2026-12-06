"""Measure source-only loss-gradient geometry on fixed parent parameter groups."""

import importlib
import json
from pathlib import Path

import torch

from experiments import pamf_lora_main
from experiments.cric_dura_comparison.io import read, tensor


def components(name):
    parts = name.split('.')
    return '.'.join(parts[:2]) if parts[0] == 'priors' else parts[0]


def geometry(a, b):
    whole_a, whole_b = torch.cat([x.flatten() for x in a]), torch.cat([x.flatten() for x in b])
    return [float(torch.dot(whole_a, whole_b) / (whole_a.norm() * whole_b.norm()).clamp_min(1e-16)),
            float((.35 / .65) * whole_a.norm() / whole_b.norm().clamp_min(1e-16))]


def main():
    project = Path.cwd().parent.parent
    release = project / 'releases' / '20261126-phase1-lora-w24-half-primary-s2026112991-r01-release'
    rt = read(release / 'runtime.json')
    pamf_lora_main.__path__.append(str(release / 'experiments' / 'pamf_lora_main'))
    from experiments.pamf_lora_main.runner import activate
    from experiments.pamf_lora_main.w24_outer_objective_source import load_candidate, objective_for
    from experiments.pamf_lora_main.w24_wide_transfer import load_restorer, training_runtime

    activate(rt)
    source = Path(rt['source_root'])
    contract = read(source / 'contract.json')
    _, tracker, _, _ = load_restorer(*training_runtime(rt), contract, 'cpu')
    model, checkpoint = load_candidate(Path(rt['source_parent']), contract, 'cpu')
    model.requires_grad_(True)
    training = importlib.import_module('lora_wide_dura_archive.dura_w24_train')
    model_code = importlib.import_module('lora_wide_dura_archive.dura_w24_model')
    engine = importlib.import_module('lora_wide_dura_archive.channel_blind_source')
    iq, rx, _, _ = training.source_role(source, contract, 'U_s')
    _, _, held = engine.partition(rx, fit=4000)
    ids = held.reshape(5, 100)[:, :8]
    batches = tensor(iq[ids.flatten()].view('float32'), 'cpu').view(torch.complex64).chunk(5)
    calculate = objective_for(model_code)
    rng = torch.Generator().manual_seed(2026112996)
    named = list(model.named_parameters())
    params = tuple(value for _, value in named)
    groups = {key: [i for i, (name, _) in enumerate(named) if components(name) == key]
              for key in sorted({components(name) for name, _ in named})}
    groups['all'] = range(len(named))
    records = []
    for raw in batches:
        _, values = calculate(model, tracker, raw, rng, with_identity=False, recipe=training.RECIPE, step=40000)
        full = torch.autograd.grad(values[2], params, retain_graph=True)
        half = torch.autograd.grad(values[3], params)
        records.append({key: geometry([full[i] for i in ids], [half[i] for i in ids]) for key, ids in groups.items()})
    print(json.dumps(dict(packets=40, rx_batches=5, seed=2026112996, F_reads=0, target_reads=0, label_reads=0,
                          parent_steps=checkpoint['steps'], cosine_and_weighted_ratio=records)))


if __name__ == '__main__':
    main()
