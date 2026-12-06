"""Measure actual source-only spectral router weight and edit distributions after freeze."""
import importlib
import json
from pathlib import Path

import torch

from experiments.cric_dura_comparison.io import read, tensor
from experiments.pamf_lora_main.runner import activate
from experiments.pamf_lora_main.w24_third_prior import EXPERT_ARMS, EXPERT_RUN, load_candidate
from experiments.pamf_lora_main.w24_wide_transfer import load_restorer, training_runtime

ROOT = Path.cwd()
runtime = read(ROOT / 'runtime.json')
run = Path(runtime['run_root'])
assert runtime['run_id'] == EXPERT_RUN and read(run / 'state.json')['status'] in (
    'SOURCE_SCORED', 'FORMAL_PREDICTING', 'PREDICTIONS_FROZEN')
activate(runtime)
torch.set_num_threads(2)
device = 'cpu'
source_path = Path(runtime['source_root'])
archive_path, original_root = training_runtime(runtime)

# Initialize the archive namespace via the same verified recovery loader as prediction.
original = importlib.import_module('experiments.pamf_lora_main.full_packet_views')
contract = original.source_contract(source_path)
_, tracker, _, _ = load_restorer(archive_path, original_root, contract, device)
training = importlib.import_module('lora_wide_dura_archive.dura_w24_train')
waveform = importlib.import_module('lora_wide_dura_archive.dura_w24_model')
source_reader = importlib.import_module('lora_wide_dura_archive.channel_blind_source')
iq, rx, _, _ = training.source_role(source_path, contract, 'U_s')
_, _, held = source_reader.partition(rx, fit=4000)
panel = held.reshape(5, 100)[:, :12].reshape(-1)
packets = tensor(iq[panel].view('float32'), device).view(torch.complex64)
arms = [load_candidate(run, contract, device, arm)[0] for arm in EXPERT_ARMS]
prng = torch.Generator(device=device).manual_seed(2026112996)

@torch.no_grad()
def analyze():
    weights = {f'{arm}/{view}': [] for arm in EXPERT_ARMS for view in ('generic','clean')}
    changes = {key: [] for key in weights}
    for raw in packets.split(4):
        raw = raw / raw.abs().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        generic = training.condition_waveforms(raw.unflatten(-1, (8, 1024)), prng).flatten(-2)
        for view, received in (('generic', generic), ('clean', raw)):
            iq = tracker.aperture(received)
            y, _, quality, rms = waveform.coordinates(tracker, waveform.real_iq(iq[..., :384]))
            for arm, model in zip(EXPERT_ARMS, arms, strict=True):
                restored, logits, _, _ = model.estimate(y, quality, rms, iq[..., 384:])
                key = f'{arm}/{view}'
                weights[key].append(logits.softmax(-1))
                changes[key].append((restored - y).abs().square().mean((-2,-1)).sqrt())
    result = {}
    for key, values in weights.items():
        joined = torch.cat(values)
        change = torch.cat(changes[key])
        result[key] = dict(mean_weights=joined.mean((0,1,2)).tolist(), band_mean_weights=joined.mean((0,1)).tolist(),
                           local_weight_spread=joined.std((1,2), unbiased=False).mean().item(),
                           median_edit_rms=change.median().item())
    print(json.dumps(dict(packets=len(panel), weight_order=['direct','dura_half','dura_full','unet_half','unet_full'],
                          target_reads=0, classifier_reads=0, source_truth_reads=0, results=result), indent=2))

analyze()
