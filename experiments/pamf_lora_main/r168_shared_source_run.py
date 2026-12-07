"""Run the first Dual-domain R168 source falsification with an independent scorer."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix, eye
import torch

from .fixed_action_noise import replace_noise
from .observation_gain_exact_source_v_action import action_from_trace, replay, shared
from .observation_gain_train import SCENES
from .physical_inverse import ReplayAction
from .r168_shared_trainable import SharedRestorer, energy, solve
from .simulator_inversion import expected_noise_power
from .simulator_joint_restorer import SimulatorAction, complex_tensor


SIDES = ("lora", "wisig")
ARMS = ("shared", *SIDES)
VIEWS = ("clean", *SCENES)
MODES = ("raw", "subtract_oracle", "oracle_r168", "shared_oracle_subtract", "shared_iq",
         "local_oracle_subtract", "local_iq")
REFERENCE = "20261207-diagnostic-source-v-simulator-measurement-carry-recovery-lora-wisig-s2026120541-r168"
SEED = 2026120722
POOL_PER_RX = 64
EVAL_PER_RX = 12
STAGES = (100, 50, 90)
BATCH = 4
LR = (.001, .001, .00025)
read, write, atomic = replay.read, replay.write, replay.atomic


def bind_simulator(rt):
    code = Path(rt["release_root"]) / "code"
    sys.path.insert(0, str(code))
    from leo_practical import channel

    if not Path(channel.__file__).is_relative_to(code):
        raise ValueError("Wrong Practical simulator for the registered run")
    shared.prior.base.numerical_policy()


def source_u(rt, side, count):
    source, ids, rx = shared.source_access(rt, Path(rt["project"]), side)
    rng = np.random.default_rng(SEED)
    chosen = np.concatenate([rng.choice(np.flatnonzero(rx == key), count, replace=False)
                             for key in np.unique(rx)])
    if len(chosen) != count * 5:
        raise ValueError("Expected the five registered source receivers")
    packets = replay.protocol.original.packets(source, ids[chosen], side)
    return packets, ids[chosen], rx[chosen]


def iq(values, device="cuda"):
    return complex_tensor(np.ascontiguousarray(values, dtype=np.complex64), device)


def identity_action(n):
    return ReplayAction(eye(n, format="csr"), np.ones(n), np.zeros(n))


def probes(clean, rng):
    broad = (rng.standard_normal(len(clean)) + 1j * rng.standard_normal(len(clean))) / np.sqrt(2)
    band = abs(np.fft.fft(clean))
    band = np.sqrt(band / max(np.linalg.norm(band) / np.sqrt(len(band)), 1e-12))
    second = (rng.standard_normal(len(clean)) + 1j * rng.standard_normal(len(clean))) / np.sqrt(2)
    in_band = np.fft.ifft(np.fft.fft(second) * band)
    in_band /= max(np.sqrt(np.mean(abs(in_band)**2)), 1e-12)
    return np.asarray((broad, 1j * broad, in_band, 1j * in_band), dtype=np.complex64)


def warp(n, offset, drift, reflect):
    time = np.arange(n)
    coord = time - offset - drift * np.linspace(-1., 1., n)
    start = np.floor(coord).astype(int)
    fraction = coord - start
    rows = np.repeat(time, 2)
    cols = np.column_stack((start, start + 1)).ravel()
    value = np.column_stack((1. - fraction, fraction)).ravel()
    if reflect:
        cols = np.abs((cols + n - 1) % (2 * (n - 1)) - (n - 1))
    valid = (cols >= 0) & (cols < n)
    return csr_matrix((value[valid], (rows[valid], cols[valid])), shape=(n, n))


def training_case(side, packet, ident, rx, index, *, with_action=False, with_power=False):
    from leo_practical.channel import ChannelStream, Config, normalize_input, receiver_for_session, stable_seed

    scene = VIEWS[index % len(VIEWS)]
    x, _ = normalize_input(packet)
    rng = np.random.default_rng(stable_seed(SEED, "paired-fit", side, str(ident)))
    n = len(x)
    action, noise_power = None, 0.
    if scene == "clean":
        y, z = np.stack((x, x)), x
        if with_action or not with_power:
            action = identity_action(n)
    else:
        lora = side == "lora"
        sf, fc = shared.NATIVE_RF_HZ[side]
        cfg = Config(fs_hz=sf, fc_hz=fc, scenario=scene, processing_route="full",
                     mode="post_sync", equalization_enabled=False, boundary="require_context" if lora else "reflect",
                     reference_snr_db=float(rng.choice((24., 30., 36.))))
        stream = ChannelStream(cfg, stable_seed(SEED, "fit-scene", side, scene, str(ident)),
                               receiver_for_session(cfg, SEED, f"{side}/rx{rx}"))
        coords = np.linspace(-1., 1., n)
        perturb = index % 4 == 0
        mapping = warp(n, rng.uniform(-2., 2.), rng.uniform(-1.3, 1.3), not lora) if perturb else eye(n, format="csr")
        shaped = np.asarray(mapping @ x, dtype=x.dtype)
        latency = cfg.fractional_delay_half_length
        aperture = slice(latency, latency + n) if lora else slice(0, n)
        base = np.pad(shaped, (0, latency)) if lora else shaped
        before = np.zeros(stream.history_size, dtype=base.dtype) if lora else None
        observed, meta, trace = stream.process(base, preceding_context=before, return_traces=True,
                                               return_operator=True)
        alternate, z = replace_noise(observed, meta, trace, rng)
        rotation = np.exp(1j * (rng.uniform(-1., 1.) * coords + rng.uniform(-1., 1.) * coords**2)) if perturb else 1.
        y, z = rotation * np.stack((observed[aperture], alternate[aperture])), rotation * z[aperture]
        if with_action or not with_power:
            true, _ = action_from_trace(shaped, aperture, 0 if lora else stream.history_size, meta, trace)
            action = ReplayAction(true.propagation @ mapping, true.main * rotation, true.image * rotation)
            np.testing.assert_allclose(action(x), z, atol=3e-6, rtol=3e-5)
        if with_power:
            noise_power = expected_noise_power(meta, trace, aperture)
    if with_power:
        return tuple(np.asarray(a, dtype=np.complex64) for a in (x, y, z)), action, noise_power
    if with_action:
        return tuple(np.asarray(a, dtype=np.complex64) for a in (x, y, z)), action
    bank = probes(x, rng)
    response = np.stack([action(p) for p in bank])
    return tuple(np.asarray(a, dtype=np.complex64) for a in (x, y, z, bank, response))


def prepare(rt, side):
    bind_simulator(rt)
    packets, ids, rx = source_u(rt, side, POOL_PER_RX)
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = (pool.submit(training_case, side, row, ident, receiver, i)
                for i, (row, ident, receiver) in enumerate(zip(packets, ids, rx, strict=True)))
        values = tuple(np.stack(group) for group in zip(*(job.result() for job in jobs), strict=True))
    with (Path(rt["run_root"]) / f"{side}-source-u.npz").open("xb") as out:
        np.savez(out, *values)
    print("SOURCE_U_POOL", side, len(ids), flush=True)


def relative(estimated, expected, scale=None):
    if scale is None:
        scale = energy(expected).clamp_min(1e-5)
    return (energy(estimated - expected) / scale).mean()


def probe_loss(action, bank, known):
    predicted = torch.stack([action.apply(wave) for wave in bank.unbind(dim=1)], dim=1)
    direct = .5 * (predicted[:, ::2] - 1j * predicted[:, 1::2])
    image = .5 * (predicted[:, ::2] + 1j * predicted[:, 1::2])
    target = .5 * (known[:, ::2] - 1j * known[:, 1::2])
    target_image = .5 * (known[:, ::2] + 1j * known[:, 1::2])
    scale = energy(target).clamp_min(.01)
    return relative(direct, target, scale) + 3. * relative(image, target_image, scale)


def loss(model, rows, stage, view):
    clean, pair, noiseless, bank, known = rows
    y = pair[:, view]
    result = model.estimate(y)
    operator = probe_loss(result.action, bank, known) + .5 * relative(result.action.apply(clean), noiseless)
    if stage == 0:
        return operator
    # Bound the edit and supervise remaining noise in the same capture frame.
    residual = energy(result.observation - noiseless).detach()
    normalized = (residual / energy(y).detach().clamp_min(1e-6)).clamp(1e-6, 1.)
    variance = (result.variance / energy(y).clamp_min(1e-6)).clamp_min(1e-6)
    observation = relative(result.observation, noiseless, energy(y).clamp_min(.01))
    observation = observation + .015 * (variance.log() - normalized.log()).square().mean()
    if stage == 1:
        return observation
    restored = solve(result.observation, result.action, result.variance)
    return .45 * operator + observation + .5 * relative(restored, clean)


def model_parameters(model, stage):
    """The intermediate fit updates the disturbance and variance heads."""
    for part in (model.samples, model.local, model.context):
        part.requires_grad_(stage != 1)
    model.disturbance.requires_grad_(stage != 0)
    model.variance_head.requires_grad_(stage != 0)
    model.train()


def capacity_reference(model, pool):
    """Fit controls directly on legal U, holding out the independent band probe."""
    rows = torch.tensor([1, 2, 3, 4, 5, 6], device=pool[0].device)
    clean, pair, signal, bank, known = (tensor[rows] for tensor in pool)
    y = pair[:, 0]
    with torch.no_grad():
        features, _, initial = model.encode(y)
        local_initial = model.raw_action(features)
    values = torch.nn.Parameter(initial)
    local = torch.nn.Parameter(local_initial)
    optim = torch.optim.Adam((values, local), lr=.025)
    for _ in range(40):
        optim.zero_grad(set_to_none=True)
        action = model.compile_action(y, values, local)
        objective = (probe_loss(action, bank[:, :2], known[:, :2])
                     + .5 * relative(action.apply(clean), signal))
        objective.backward()
        optim.step()
    with torch.no_grad():
        action = model.compile_action(y, values, local)
        estimated = torch.stack([action.apply(p) for p in bank[:, 2:].unbind(1)], dim=1)
        held = (energy(estimated - known[:, 2:]) / energy(known[:, 2:]).clamp_min(1e-5)).mean(1)
        return dict(held_probe_nmse=held.flatten().tolist(), packets=len(y), steps=40)


def fit(rt):
    bind_simulator(rt)
    root = Path(rt["run_root"])
    pools = {}
    for side in SIDES:
        with np.load(root / f"{side}-source-u.npz", allow_pickle=False) as data:
            pools[side] = tuple(iq(data[key]) for key in data.files)
        if len(pools[side][0]) != 5 * POOL_PER_RX:
            raise ValueError("Source U preparation count does not match registration")
    torch.manual_seed(SEED)
    prototype = SharedRestorer().cuda()
    capacity = {side: capacity_reference(prototype, pool) for side, pool in pools.items()}
    write(root / "capacity.json", capacity)
    print("SOURCE_OPERATOR_CAPACITY_REFERENCE", capacity, flush=True)
    models = {arm: SharedRestorer().cuda() for arm in ARMS}
    for model in models.values():
        model.load_state_dict(prototype.state_dict())
    rng = np.random.default_rng(SEED + 1)
    seen = {side: set() for side in SIDES}
    elapsed = perf_counter()
    for stage, steps in enumerate(STAGES):
        for model in models.values():
            model_parameters(model, stage)
        optim = {name: torch.optim.AdamW(model.parameters(), lr=LR[stage], weight_decay=1e-4)
                 for name, model in models.items()}
        for step in range(steps):
            batch = {}
            for side, pool in pools.items():
                rows = rng.choice(len(pool[0]), BATCH, replace=False)
                seen[side].update(rows.tolist())
                index = torch.tensor(rows.tolist(), dtype=torch.long, device=pool[0].device)
                batch[side] = tuple(values.index_select(0, index) for values in pool)
            stats = {}
            view = step % 2
            for arm, model in models.items():
                optim[arm].zero_grad(set_to_none=True)
                domains = SIDES if arm == "shared" else (arm,)
                value = sum(loss(model, batch[side], stage, view) for side in domains) / len(domains)
                if not torch.isfinite(value):
                    raise FloatingPointError(f"Nonfinite training loss at stage {stage}, arm {arm}")
                value.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optim[arm].step()
                stats[arm] = float(value.detach())
            if step == 0 or (step + 1) % 10 == 0 or step + 1 == steps:
                print("SOURCE_FIT_STEP", stage + 1, step + 1, steps, stats, flush=True)
    for arm, model in models.items():
        folder = root / "models" / arm
        folder.mkdir(parents=True)
        with (folder / "model.pt").open("xb") as out:
            torch.save(model.state_dict(), out)
    write(root / "fit.json", dict(status="WEIGHTS_FROZEN", commit=rt["code_commit"], seeds=SEED,
                                 stages=STAGES, lr=LR, physical_packets={s: len(x) for s, x in seen.items()},
                                 params=sum(p.numel() for p in prototype.parameters()),
                                 seconds=perf_counter()-elapsed, peak_mib=torch.cuda.max_memory_allocated()/2**20,
                                 source_v_reads=0, source_truth_reads=0, target_reads=0))


def scoring_reader(rt, side):
    from experiments.cric_dura_comparison.bootstrap import activate
    from .dura_real_gain_fit import activate_wisig_archive
    from .shared_dura_realgain_run import REFERENCE as WISIG_READER

    activate(rt)
    if side == "wisig":
        activate_wisig_archive(Path(rt["project"]) / "releases" / WISIG_READER)
    return shared.route.joint.source_teacher(rt, side, differentiable=False)


def classify(reader, wave, side):
    result = reader(wave)
    expected = shared.prior.lag.parent.gain.validation.CLASSES_PER_SIDE[side]
    if result.shape != (len(wave), expected) or not torch.isfinite(result).all():
        raise ValueError(f"Invalid frozen reader output for {side}")
    return np.asarray(result.argmax(-1).tolist(), dtype=np.int16)


@torch.no_grad()
def smoke(rt, side):
    bind_simulator(rt)
    torch.manual_seed(SEED)
    model = SharedRestorer().cuda().eval()
    packets, _, _ = source_u(rt, side, 1)
    raw = iq(packets[:2])
    reader = scoring_reader(rt, side)
    wave = model(raw)
    if wave.shape != raw.shape:
        raise ValueError("Shared model changed native IQ length")
    classify(reader, wave, side)
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, raw.shape[-1], flush=True)


def panel(project, side):
    root = project / "runs" / REFERENCE
    parent = read(root / "state.json")
    if parent["status"] != "SOURCE_SCORED" or parent["target_reads"] != 0:
        raise ValueError("Expected independently completed source-only R168")
    with np.load(root / side / "predictions.npz", allow_pickle=False) as data:
        ids, rx, day = (data[key] for key in ("ids", "rx", "day"))
    rng = np.random.default_rng(SEED + 2)
    chosen = np.sort(np.concatenate([rng.choice(np.flatnonzero(rx == key), EVAL_PER_RX, replace=False)
                                     for key in np.unique(rx)]))
    if len(chosen) != EVAL_PER_RX * 5 or len(np.unique(ids[chosen])) != len(chosen):
        raise ValueError("Expected the balanced, fixed source V subset")
    return ids[chosen], rx[chosen], day[chosen]


def evaluation_case(raw, scene, trace, side):
    from leo_practical.channel import normalize_input

    if scene == "clean":
        x = normalize_input(raw)[0] if side == "lora" else raw
        return x, x, x, identity_action(len(x))
    observed, clean_signal, x, *parts = trace()
    action, _ = action_from_trace(x, *parts)
    return x, observed, clean_signal, action


@torch.no_grad()
def predict(rt, side):
    bind_simulator(rt)
    root, project = Path(rt["run_root"]), Path(rt["project"])
    fit_info = read(root / "fit.json")
    if fit_info["status"] != "WEIGHTS_FROZEN" or fit_info["commit"] != rt["code_commit"]:
        raise ValueError("Expected frozen weights from the registered source-only fit")
    shared.source_access(rt, project, side)
    models = {}
    for name in ("shared", side):
        model = SharedRestorer().cuda().eval()
        model.load_state_dict(torch.load(root / "models" / name / "model.pt", weights_only=True))
        models[name] = model
    reader = scoring_reader(rt, side)
    ids, rx, day = panel(project, side)
    clean, render = replay.replay_inputs(project, side, ids, rx, day, with_action=True)
    all_labels, errors = [], []
    rng = np.random.default_rng(SEED + 3)
    for scene in VIEWS:
        labels, probes_nmse = [], []
        for start in range(0, len(ids), BATCH):
            part = range(start, min(start+BATCH, len(ids)))
            cases = [evaluation_case(clean[i], scene, lambda i=i: render(i, scene), side) for i in part]
            raw, signal = (iq(np.stack([case[k] for case in cases])) for k in (1, 2))
            estimated = [model.estimate(raw) for model in models.values()]
            full = [solve(result.observation, result.action, result.variance) for result in estimated]
            # The two hybrid arms consume exactly the same denoised tensor and zero nominal noise.
            zero = raw.real.new_zeros((len(raw), 1))
            z = raw - (raw - signal)
            known = SimulatorAction.pack([case[3] for case in cases], raw.device)
            exact = solve(z, known, zero)
            hybrid = [solve(z, result.action, zero) for result in estimated]
            bank = iq(np.stack([probes(case[0], rng) for case in cases]))
            baseline = torch.stack([known.apply(p) for p in bank.unbind(dim=1)], dim=1)
            delta = []
            for result in estimated:
                predicted = torch.stack([result.action.apply(p) for p in bank.unbind(dim=1)], dim=1)
                errs = energy(predicted - baseline) / energy(baseline).clamp_min(1e-9)
                delta.append(errs.mean(1).flatten().tolist())
            probes_nmse.append(delta)
            modes = (raw, z, exact, hybrid[0], full[0], hybrid[1], full[1])
            labels.append(np.stack([classify(reader, wave, side) for wave in modes]))
        all_labels.append(np.concatenate(labels, axis=1))
        errors.append(np.concatenate(probes_nmse, axis=1))
        print("SOURCE_CONDITION_FROZEN", side, scene, len(ids), flush=True)
    with (root / f"{side}-predictions.npz").open("xb") as saved:
        np.savez(saved, decisions=all_labels, probe_nmse=errors, ids=ids, rx=rx, day=day)


def score(rt):
    from .unified_inherited_v_truth import source_truth

    root, project = Path(rt["run_root"]), Path(rt["project"])
    proof = read(root / "predictions.json")
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN"
            or proof != dict(status="PREDICTIONS_FROZEN", modes=list(MODES), views=list(VIEWS),
                             commit=rt["code_commit"], source_truth_reads=0, target_reads=0)):
        raise ValueError("Both complete frozen prediction matrices are required before source truth")
    matrices = {}
    for side in SIDES:
        with np.load(root / f"{side}-predictions.npz", allow_pickle=False) as data:
            matrices[side] = [data[key] for key in ("decisions", "probe_nmse", "ids", "rx", "day")]
        decisions, errs, ids, rx, day = matrices[side]
        n = EVAL_PER_RX * 5
        if (decisions.shape != (len(VIEWS), len(MODES), n) or errs.shape != (len(VIEWS), 2, n)
                or not np.isfinite(errs).all() or not all(np.array_equal(a, b)
                    for a, b in zip((ids, rx, day), panel(project, side), strict=True))):
            raise ValueError("Frozen matrix does not match the preregistered source panel")
    rng = np.random.default_rng(SEED + 4)
    results = {}
    for side, (decisions, errs, ids, rx, day) in matrices.items():
        truth = source_truth(project, side, ids, rx)
        hits = decisions == truth
        groups = [np.flatnonzero(rx == key) for key in np.unique(rx)]
        draws = np.concatenate([rng.choice(group, (2000, len(group))) for group in groups], axis=1)
        by_scene = {}
        for idx, view in enumerate(VIEWS):
            row = {}
            for m, mode in enumerate(MODES):
                found = hits[idx, m]
                delta = found.astype(np.int8) - hits[idx, 0]
                row[mode] = dict(correct=int(found.sum()), fixed=int((delta > 0).sum()),
                                 harmed=int((delta < 0).sum()), ci95_pp=np.quantile(
                                     delta[draws].mean(-1) * 100, [.025, .975]).tolist(),
                                 rx={str(key): int(found[rx == key].sum()) for key in np.unique(rx)})
            row["probe_nmse_median"] = dict(zip(("shared", "local"), np.median(errs[idx], axis=1).tolist()))
            by_scene[view] = row
        comparisons = {"vs_raw": hits[1:, 4].astype(np.int8)-hits[1:, 0],
                       "vs_local": hits[1:, 4].astype(np.int8)-hits[1:, 6]}
        results[side] = dict(packets=len(ids), scenes=by_scene,
                             paired_six={k: dict(net=int(v.sum()), ci95_pp=np.quantile(
                                 v.mean(0)[draws].mean(-1) * 100, [.025, .975]).tolist())
                                         for k, v in comparisons.items()})
    write(root / "scores.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0, results=results))
    print("INDEPENDENT_SOURCE_TRUTH_LAST_COMPLETE", len(SIDES), len(VIEWS), EVAL_PER_RX*5, flush=True)


def dispatch(runtime, rt):
    root = Path(rt["run_root"])
    root.mkdir()
    atomic(root / "state.json", dict(status="RUNNING", target_reads=0))
    try:
        stages = [*(("smoke", side) for side in SIDES), *(("prepare", side) for side in SIDES),
                  ("fit", None), *(("predict", side) for side in SIDES), ("score", None)]
        for name, side in stages:
            if name == "score":
                if not all((root / f"{item}-predictions.npz").is_file() for item in SIDES):
                    raise ValueError("Both source prediction files are required")
                write(root / "predictions.json", dict(status="PREDICTIONS_FROZEN", modes=MODES, views=VIEWS,
                                                     commit=rt["code_commit"], source_truth_reads=0, target_reads=0))
                atomic(root / "state.json", dict(status="PREDICTIONS_FROZEN", target_reads=0))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if name in ("prepare", "score") else str(rt["gpu"]),
                       OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2")
            log_name = name if side is None else f"{name}-{side}"
            with (root / f"{log_name}.log").open("x", encoding="utf-8") as log:
                argv = [rt["python"], "-u", "-m", rt["runner"], name, str(runtime)]
                if side is not None:
                    argv.append(side)
                child = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT)
                print("WORKER", log_name, child.pid, env["CUDA_VISIBLE_DEVICES"], flush=True)
                if child.wait():
                    raise RuntimeError(f"{log_name} failed")
        atomic(root / "state.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0))
    except (OSError, RuntimeError, ValueError) as exc:
        atomic(root / "state.json", dict(status="TECHNICAL_FAILURE", reason=str(exc), target_reads=0))
        raise


def main():
    parser = argparse.ArgumentParser()
    stages = {"smoke": smoke, "prepare": prepare, "fit": fit, "predict": predict, "score": score}
    parser.add_argument("action", choices=("dispatch", *stages))
    parser.add_argument("runtime", type=Path)
    parser.add_argument("side", nargs="?", choices=SIDES)
    args = parser.parse_args()
    if (args.action in ("smoke", "prepare", "predict")) != (args.side is not None):
        parser.error("smoke, prepare and predict require exactly one dataset")
    rt = read(args.runtime)
    if args.action == "dispatch":
        dispatch(args.runtime, rt)
    else:
        stages[args.action](rt, args.side) if args.side else stages[args.action](rt)


if __name__ == "__main__":
    main()
