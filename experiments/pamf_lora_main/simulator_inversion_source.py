"""Fit the simulator-assisted inverse gains on same-side source-U pairs."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import tensor

from . import observation_gain_clean_source as protocol
from .observation_gain_train import SCENES, relative_error, simulate_packet
from .shared_iq_restorer import power
from .shared_iq_restorer_train import schedule_batch
from .simulator_inversion import BANDS, FEATURES, RIDGE_FLOOR, InverseGain, band_masks, inverse_evidence, inverse_system


ARMS = ("fixed", "conditional")
STEPS, BATCH = 1280, 20
WORKERS, BLOCK = 8, 8


def evidence_block(rows, rf, policy):
    batch = []
    for raw, pid, receiver, scene, causal in rows:
        clean, _, observed, _, _, action, noise_power = simulate_packet(
            raw, pid, receiver, SCENES[scene], causal, *rf, policy, oracle=True, native_metadata=True)
        system = inverse_system(action)
        given = [inverse_evidence(action, wave, noise_power, system=system) for wave in observed]
        batch.append((clean, observed, *(np.stack(values) for values in zip(*given, strict=True))))
    return tuple(np.stack(values) for values in zip(*batch, strict=True))


def prepare_evidence(runtime, side, project, folder, cfg):
    shared = protocol.shared
    source, ids, receivers = shared.source_access(runtime, project, side)
    pool = project / "runs" / protocol.LARGE_SOURCE_RUN / side
    with np.load(pool / "expanded_selection.npz", allow_pickle=False) as selected:
        fit, rx, scenes, causal = (selected[key] for key in ("fit_ids", "fit_rx", "scenes", "causal"))
    count = len(fit)
    legal = dict(zip(ids.tolist(), receivers.tolist(), strict=True))
    if (count != 5 * protocol.LARGE_SOURCE_PER_RECEIVER or len(np.unique(fit)) != count
            or any(legal.get(pid) != key for pid, key in zip(fit.tolist(), rx.tolist(), strict=True))):
        raise ValueError("Expected separated, balanced same-side source-U physical IDs")
    pairs = torch.load(str(pool / "expanded_pairs.pt"), weights_only=True, mmap=True, map_location="cpu")
    packets = protocol.original.packets(source, fit, side)
    length = packets.shape[-1]
    shapes = {"front": ((count, 2, length), np.complex64), "delivered": ((count, 2, BANDS, length), np.complex64),
              "features": ((count, 2, FEATURES, BANDS), np.float32)}
    files = {key: np.lib.format.open_memmap(folder / f"{key}.npy", mode="w+", dtype=dtype, shape=shape)
             for key, (shape, dtype) in shapes.items()}
    paths = sys.path[:]
    limits = {key: os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    try:
        release = Path(runtime["release_root"])
        sys.path[:0] = [str(release), str(release / "code")]
        os.environ.update(dict.fromkeys(limits, "1"))
        with ProcessPoolExecutor(max_workers=WORKERS, mp_context=multiprocessing.get_context("spawn")) as workers:
            for group_start in range(0, count, WORKERS * 2 * BLOCK):
                starts = range(group_start, min(group_start + WORKERS * 2 * BLOCK, count), BLOCK)
                jobs = []
                for start in starts:
                    stop = min(start + BLOCK, count)
                    fields = (values[start:stop] for values in (packets, fit, rx, scenes, causal))
                    rows = list(zip(*fields, strict=True))
                    jobs.append((start, stop, workers.submit(evidence_block, rows, shared.NATIVE_RF_HZ[side], cfg["sampling"])))
                for start, stop, job in jobs:
                    clean, observed, *columns = job.result()
                    if (not torch.equal(tensor(clean.view(np.float32)).view(torch.complex64), pairs["clean"][start:stop])
                            or not torch.equal(tensor(observed.view(np.float32)).view(torch.complex64),
                                               pairs["observed"][start:stop])):
                        raise ValueError(f"Simulator assistance does not replay the verified source U at {start}:{stop}")
                    for key, values in zip(files, columns, strict=True):
                        files[key][start:stop] = values
                    if stop % 256 == 0 or stop == count:
                        print("SOURCE_U_INVERSE_EVIDENCE", side, stop, count, flush=True)
    finally:
        sys.path[:] = paths
        for key, value in limits.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    for file in files.values():
        file.flush()
    data = {key: np.load(folder / f"{key}.npy", mmap_mode="r") for key in files}
    return pairs["clean"], data, count


def identity_evidence(clean, masks):
    front = clean / (1. + RIDGE_FLOOR)
    spectrum = torch.fft.fft(clean, norm="ortho").unsqueeze(1) * masks
    prior = spectrum / (1. + RIDGE_FLOOR)
    residual_bands = torch.fft.ifft(spectrum - prior, norm="ortho")
    delivered = residual_bands / (1. + RIDGE_FLOOR)
    energy = power(clean).clamp_min(1e-12)
    delivered_energy = power(delivered)
    alignment = (front[:, None].conj() * delivered).real.mean(-1, keepdim=True)
    alignment = alignment / (power(front).unsqueeze(1) * delivered_energy + 1e-24).sqrt()
    features = torch.cat((torch.log1p(power(residual_bands) / energy.unsqueeze(1)),
                          torch.log1p(power(prior) / energy.unsqueeze(1)),
                          torch.log1p(power(spectrum) / energy.unsqueeze(1)), alignment,
                          torch.zeros_like(alignment)), dim=-1).transpose(1, 2)
    return front, delivered, features


def train_gain(mode, clean, data, seed, *, device="cuda", steps=STEPS):
    torch.manual_seed(seed)
    net = InverseGain(mode).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=2e-4)
    rng = np.random.default_rng(seed)
    seen = set()
    count = len(clean)
    if count % 5:
        raise ValueError("Five matched receiver groups are required")
    masks = tensor(band_masks(clean.shape[-1]), device).unsqueeze(0)
    started = time.perf_counter()
    for step in range(steps):
        indices, _ = schedule_batch(rng, 5, count // 5, BATCH)
        seen.update(indices.tolist())
        target = clean[tensor(indices.astype(np.int64, copy=False))].to(device)
        front, delivered = (tensor(data[key][indices].view(np.float32), device).view(torch.complex64)
                            for key in ("front", "delivered"))
        features = tensor(data["features"][indices], device)
        output = net(front.flatten(0, 1), delivered.flatten(0, 1), features.flatten(0, 1)).view_as(front)
        normalization = power(target).clamp_min(1e-6)
        recovered = relative_error(output, target[:, None], normalization[:, None])
        paired = relative_error(output[:, 0], output[:, 1], normalization)
        identity = relative_error(net(*identity_evidence(target, masks)), target, normalization)
        loss = recovered + .35 * paired + .5 * identity
        if not bool(loss.isfinite()):
            raise FloatingPointError("Nonfinite inverse gain objective")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step == 0 or (step + 1) % 80 == 0 or step + 1 == steps:
            print("SOURCE_INVERSE_FIT", mode, step + 1, recovered.item(), paired.item(), identity.item(), flush=True)
    return net.eval(), dict(steps=steps, source_pool_packets=count, physical_packets=len(seen),
                           parameter_count=sum(p.numel() for p in net.parameters()), elapsed_seconds=time.perf_counter() - started)


def fit_registered(runtime, side, project, root, cfg):
    folder = root / side
    started = time.perf_counter()
    clean, data, count = prepare_evidence(runtime, side, project, folder, cfg)
    protocol.write(folder / "inverse-prepare.json", dict(status="READY", source_role="U_s", packets=count,
                   exact_observed_replay=True, target_reads=0, source_v_reads=0,
                   elapsed_seconds=time.perf_counter() - started))
    seed = cfg["source_screen"]["model_seed"]
    for mode in ARMS:
        result, evidence = train_gain(mode, clean, data, seed)
        row = folder / mode
        row.mkdir()
        with (row / "model.pt").open("xb") as stream:
            torch.save(dict(mode=mode, state_dict=result.state_dict()), stream)
        protocol.write(row / "fit.json", dict(status="WEIGHTS_FROZEN", seed=seed, mode=mode,
                       code_commit=runtime["code_commit"], initialization="fresh", effective_batch=BATCH,
                       recognizer_reads=0, source_v_reads=0, source_truth_reads=0, target_reads=0, **evidence))


def load_models(folder, code_commit, device):
    models = {}
    for mode in ARMS:
        row = folder / mode
        proof = protocol.read(row / "fit.json")
        if ((proof["status"], proof["code_commit"], proof["mode"], proof["steps"], proof["initialization"])
                != ("WEIGHTS_FROZEN", code_commit, mode, STEPS, "fresh")
                or any(proof[key] != 0 for key in ("recognizer_reads", "source_v_reads", "source_truth_reads", "target_reads"))):
            raise ValueError("Simulator-assisted recovery requires same-side freshly frozen source-U weights")
        state = torch.load(row / "model.pt", weights_only=True, map_location=device)
        if state["mode"] != mode:
            raise ValueError("Inverse gain checkpoint mode mismatch")
        model = InverseGain(mode).to(device)
        model.load_state_dict(state["state_dict"], strict=True)
        models[mode] = model.eval()
    return models
