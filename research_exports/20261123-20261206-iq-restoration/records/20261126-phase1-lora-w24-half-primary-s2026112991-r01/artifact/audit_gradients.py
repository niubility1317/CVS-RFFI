"""Compare archived full and half wave loss gradients without fitting a model."""

import importlib
import json
from pathlib import Path

import torch

from experiments import pamf_lora_main
from experiments.cric_dura_comparison.io import read, tensor


class TerminalOutput:
    def __init__(self, model):
        self.model = model

    def propose(self, observed, *args):
        with torch.no_grad():
            (coarse, first, final), *other = self.model.propose(observed, *args)
        self.final = final.requires_grad_()
        self.strength = ((final - observed).abs().square().mean((1, 2)) /
                         observed.abs().square().mean((1, 2)).clamp_min(1e-12)).sqrt().detach()
        return (coarse, first, self.final), *other


def summarize(cos, norms):
    return dict(total=len(cos), negative=int((cos < 0).sum()),
                cos_q10_q50_q90=torch.quantile(cos, cos.new_tensor([.1, .5, .9])).tolist(),
                weighted_full_to_half_norm_median=float((.35 / .65 * norms).median()))


def main():
    project = Path.cwd().parent.parent
    release = project / 'releases' / '20261126-phase1-lora-w24-band-precision-s2026112991-r01-release'
    rt = read(release / 'runtime.json')
    pamf_lora_main.__path__.append(str(release / 'experiments' / 'pamf_lora_main'))
    from experiments.pamf_lora_main.runner import activate
    from experiments.pamf_lora_main.w24_outer_objective_source import objective_for, load_candidate
    from experiments.pamf_lora_main.w24_wide_transfer import load_restorer, training_runtime

    activate(rt)
    source = Path(rt['source_root'])
    contract = read(source / 'contract.json')
    _, tracker, _, _ = load_restorer(*training_runtime(rt), contract, 'cpu')
    model, summary = load_candidate(Path(rt['source_parent']), contract, 'cpu')
    training = importlib.import_module('lora_wide_dura_archive.dura_w24_train')
    model_code = importlib.import_module('lora_wide_dura_archive.dura_w24_model')
    archive = importlib.import_module('lora_wide_dura_archive.channel_blind_source')
    iq, rx, _, _ = training.source_role(source, contract, 'U_s')
    _, _, held = archive.partition(rx, fit=4000)
    assert len(held) == 500
    ids = held.reshape(5, 100)[:, :30]
    batches = tensor(iq[ids.flatten()].view('float32'), 'cpu').view(torch.complex64)
    objective = objective_for(model_code)
    wrapper = TerminalOutput(model)
    rng = torch.Generator(device='cpu').manual_seed(2026112996)
    cosines, ratios, edits = [], [], []
    for group in batches.chunk(5):
        for data in group.split(15):
            _, values = objective(wrapper, tracker, data, rng, with_identity=False, recipe=training.RECIPE, step=40000)
            a, = torch.autograd.grad(values[2], wrapper.final, retain_graph=True)
            b, = torch.autograd.grad(values[3], wrapper.final)
            na, nb = (x.abs().square().mean((1, 2)).sqrt() for x in (a, b))
            cosine = (a * b.conj()).real.mean((1, 2)) / (na * nb).clamp_min(1e-16)
            cosines.append(cosine.unflatten(0, (-1, 3))[:, :2].flatten())
            ratios.append((na / nb.clamp_min(1e-12)).unflatten(0, (-1, 3))[:, :2].flatten())
            edits.append(wrapper.strength.unflatten(0, (-1, 3))[:, :2].flatten())
    cos, norms, strength = map(torch.cat, (cosines, ratios, edits))
    high = strength >= strength.quantile(.75)
    print(json.dumps(dict(n_source_u=len(batches), seed=2026112996, parent_steps=summary['steps'],
                          target_reads=0, F_reads=0, label_reads=0,
                          all=summarize(cos, norms), strongest_edits=summarize(cos[high], norms[high]),
                          strength_q75=float(strength.quantile(.75)))))


if __name__ == '__main__':
    main()
