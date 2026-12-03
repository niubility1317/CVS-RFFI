"""Freeze one same-dataset method's complete native seven-view predictions."""

from functools import partial
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.data import TARGET
from experiments.pamf_lora_main.dura_real_gain_formal_score import VIEWS
from experiments.pamf_lora_main.paired_restoration_training import bind_source, check_training_predecessors, dura_windows
from experiments.pamf_restoration.models import complex_iq, pair


def bind_method(runtime, dataset, method, paths):
    _, original, source, ids, model, teacher, _ = bind_source(runtime, dataset)
    from experiments.pamf_lora_main.dura_real_gain_relative_map import RelativeMapRecovery
    from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
    names = ('physical', 'gain') if method == 'fusion' else (method,)
    parents = {name: torch.load(paths[name], map_location='cpu', weights_only=True) for name in names}
    if any(p['proof']['dataset'] != dataset or p['proof']['method'] != name or p['proof']['status'] != 'FIT_FROZEN'
           for name, p in parents.items()):
        raise ValueError('Frozen branch identity or dataset differs')
    if 'physical' in parents:
        model.physical.priors.load_state_dict(parents['physical']['weights'], strict=True)
    if 'gain' in parents:
        model.packet.gain.load_state_dict(parents['gain']['weights'], strict=True)
    if method == 'dura':
        from experiments.cric_dura_comparison.g_lineage import skeleton
        recovery = skeleton('r69').to('cuda')
        recovery.load_state_dict(parents['dura']['weights'], strict=True)
        recovery.requires_grad_(False).eval()
    elif method == 'fusion':
        check_training_predecessors(method, dataset, {k: v['proof'] for k, v in parents.items()})
        folder = Path(paths['fusion'])
        proof = read(folder / 'fit.json')
        if proof.get('dataset') != dataset or proof.get('method') != 'fusion' or proof.get('status') != 'FIT_FROZEN':
            raise ValueError('The fusion source fit is not frozen for this dataset')
        trusted = TrustedStageRecovery(model, 'real_gain' if dataset == 'lora' else 'posterior').to('cuda').eval()
        gate = torch.load(folder / 'gate.pt', map_location='cuda', weights_only=True)
        with torch.no_grad():
            for key, value in gate.items():
                getattr(trusted, key).copy_(value)
        recovery = RelativeMapRecovery(trusted).to('cuda').eval()
        recovery.priors.load_state_dict(torch.load(folder / 'priors.pt', map_location='cuda', weights_only=True), strict=True)
        recovery.requires_grad_(False)
    else:
        recovery = model.requires_grad_(False).eval()
    return original, source, ids, recovery, teacher


@torch.no_grad()
def predict(runtime, dataset, method, paths, output):
    from experiments.cric_dura_comparison.bootstrap import numerical_policy
    numerical_policy()
    if dataset not in ('lora', 'wisig') or method not in ('dura', 'physical', 'gain', 'fusion'):
        raise ValueError('Unexpected prediction method or dataset')
    original, source, ids, model, teacher = bind_method(runtime, dataset, method, paths)
    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import _select_channel_code, REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_packet_batches import packet_batches
    from experiments.pamf_lora_main.w24_native_full_channel import channel_job
    from experiments.pamf_lora_main import w24_joint_pamf
    output = Path(output)
    output.mkdir(exist_ok=False)
    batch = 16 if dataset == 'lora' else 128
    classes = 10 if dataset == 'lora' else 6

    def decisions(raw):
        received = original.joint.as_complex(np.array(raw, copy=True))
        if method == 'dura':
            restored = dura_windows(model, received)
        elif method == 'physical':
            restored = model.physical(received)[0]
        elif method == 'gain':
            restored = model.packet(received)[0]
        else:
            value = model(pair(received) if dataset == 'wisig' else received)
            restored = complex_iq(value) if dataset == 'wisig' else value
        logits = teacher(restored)
        if logits.shape != (len(raw), classes) or not bool(logits.isfinite().all()):
            raise ValueError('Invalid finite same-dataset classifier output')
        return np.from_dlpack(logits.argmax(-1).to(torch.int16).cpu()).copy()

    sample = original.joint.source_io.packet_arrays(source, ids[:2], dataset)
    if decisions(sample).shape != (2,):
        raise ValueError('Real source no-query smoke failed')
    print('PAIRED_PREDICTION_REAL_SOURCE_SMOKE_PASS', dataset, method, flush=True)
    if dataset == 'lora':
        target = Path(runtime['native_target_root'])
        w24_joint_pamf.target_contract(target)
        release = Path(runtime['release_root']).resolve()
        sys.path.insert(0, str(release))
        with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn'),
                                 initializer=_select_channel_code, initargs=(release / 'code',)) as pool:
            for rx in TARGET:
                raw = w24_joint_pamf.native(target, rx, 2000)
                for view in VIEWS:
                    render = None if view == 'clean' else partial(channel_job, view, rx, fast=True)
                    batches = packet_batches(pool, raw, np.arange(2000), batch, render)
                    result = np.concatenate([decisions(wave) for wave in batches])
                    if result.shape != (2000,):
                        raise ValueError('Incomplete LoRa receiver/view')
                    with (output / f'{rx}__{view}__{method}.npy').open('xb') as stream:
                        np.save(stream, result, allow_pickle=False)
                    print('PAIRED_VIEW', dataset, method, rx, view, len(result), flush=True)
        metadata = dict(receivers=list(TARGET), per_receiver=2000, count=2000 * len(TARGET))
    else:
        reference = Path(runtime['project']) / 'runs' / REFERENCE
        manifest = read(reference / 'manifest.json')
        if (manifest['status'], manifest['count'], manifest['views'], manifest['original_IQ_bytes_reused']) != (
                'FORMAL_REFERENCE_READY', 168000, list(VIEWS), True):
            raise ValueError('Expected the fixed seven-view WiSig reference')
        physical_ids = np.load(reference / 'physical_ids.npy', allow_pickle=False)
        if physical_ids.shape != (168000,) or len(np.unique(physical_ids)) != 168000:
            raise ValueError('Invalid WiSig physical identities')
        for view in VIEWS:
            received = np.load(reference / f'{view}.npy', mmap_mode='r', allow_pickle=False)
            if received.shape != (168000, 2, 256) or received.dtype != np.float32:
                raise ValueError('Unexpected registered WiSig I/Q')
            result = np.concatenate([decisions(received[i:i+batch]) for i in range(0, len(received), batch)])
            if result.shape != (168000,):
                raise ValueError('Incomplete WiSig view')
            with (output / f'{view}.prediction.npy').open('xb') as stream:
                np.save(stream, result, allow_pickle=False)
            print('PAIRED_VIEW', dataset, method, view, len(result), flush=True)
        with (output / 'physical_ids.npy').open('xb') as stream:
            np.save(stream, physical_ids, allow_pickle=False)
        metadata = dict(count=168000)
    write(output / 'predictions-frozen.json',
          dict(status='PREDICTIONS_FROZEN', dataset=dataset, method=method,
               views=list(VIEWS), target_truth_read=False, **metadata))
