"""Train simulator-conditional recovery on the registered same-side source-U pool."""

from concurrent.futures import ThreadPoolExecutor
import math
from time import perf_counter

import numpy as np
import torch

from experiments.cric_dura_comparison.io import tensor

from . import observation_gain_clean_source as protocol
from .observation_gain_train import SCENES, simulate_packet
from .shared_iq_restorer_train import schedule_batch
from .simulator_joint_restorer import SimulatorAction, SimulatorJointRestorer, SimulatorObservation, complex_tensor, source_pair_loss


ARMS = ("gain_off", "gain")
STEPS = 1280
BATCH = 20


def _simulate(row, rf, policy):
    packet, packet_id, receiver, scene, causal = row
    clean, _, observed, noiseless, _, action, power = simulate_packet(
        packet, packet_id, receiver, SCENES[scene], causal, *rf, policy,
        oracle=True, native_metadata=True,
    )
    return clean, observed, noiseless, action, power


def _tensors(rendered, device):
    clean, views, noiseless, actions, powers = zip(*rendered, strict=True)
    metadata = SimulatorObservation(
        SimulatorAction.pack(actions, device), tensor(np.asarray(powers, dtype=np.float32)[:, None], device),
    )
    return (*(complex_tensor(np.stack(values), device) for values in (views, clean, noiseless)), metadata)


def train_registered(rt, project, root, side, cfg):
    shared = protocol.shared
    source, ids, receivers = shared.source_access(rt, project, side)
    pool_root = project / "runs" / protocol.LARGE_SOURCE_RUN
    if protocol.read(pool_root / "state.json")["status"] != "SOURCE_SCORED":
        raise ValueError("Expected the verified expanded source pool")
    pool = pool_root / side
    with np.load(pool / "expanded_selection.npz", allow_pickle=False) as selection:
        fit, rx, scenes, causal = (selection[key] for key in ("fit_ids", "fit_rx", "scenes", "causal"))
    order, count = np.unique(rx, return_counts=True)
    legal = dict(zip(ids.tolist(), receivers.tolist(), strict=True))
    if (len(order) != 5 or not (count == protocol.LARGE_SOURCE_PER_RECEIVER).all()
            or len(np.unique(fit)) != len(fit) or not np.array_equal(rx, np.repeat(order, count))
            or any(legal.get(pid) != receiver for pid, receiver in zip(fit.tolist(), rx.tolist(), strict=True))):
        raise ValueError("Expected the same-side receiver-balanced source-U selection")
    packets = protocol.original.packets(source, fit, side)
    fit_rows = list(zip(packets, fit, rx, scenes, causal, strict=True))
    paired = torch.load(str(pool / "expanded_pairs.pt"), weights_only=True, mmap=True, map_location="cpu")
    seed = cfg["source_screen"]["model_seed"]
    policy = cfg["sampling"]
    optim_cfg = cfg["optimizer"]
    rng = np.random.default_rng(policy["batch_seed"])
    models, optimizers = {}, {}
    for arm in ARMS:
        torch.manual_seed(seed)
        models[arm] = SimulatorJointRestorer().cuda().train()
        optimizers[arm] = torch.optim.AdamW(models[arm].parameters(), lr=optim_cfg["learning_rate"],
                                            weight_decay=optim_cfg["weight_decay"])
    seen = np.zeros(len(fit), dtype=bool)
    started = perf_counter()
    low, high = optim_cfg["min_learning_rate"], optim_cfg["learning_rate"]

    def render(index):
        return _simulate(fit_rows[index], shared.NATIVE_RF_HZ[side], policy)

    with ThreadPoolExecutor(max_workers=policy["workers"]) as workers:
        for step in range(STEPS):
            rows, _ = schedule_batch(rng, len(order), int(count[0]), BATCH)
            seen[rows] = True
            rendered = list(workers.map(render, rows))
            emitted = complex_tensor(np.stack([row[1] for row in rendered]), "cpu")
            if not torch.equal(emitted, paired["observed"][tensor(rows.astype(np.int64))]):
                raise ValueError("Simulator-assisted training must replay the registered received source views")
            views, clean, noiseless, metadata = _tensors(rendered, "cuda")
            losses = {}
            lr = low + .5 * (high - low) * (1 + math.cos(math.pi * step / (STEPS - 1)))
            for arm, model in models.items():
                optim = optimizers[arm]
                optim.param_groups[0]["lr"] = lr
                optim.zero_grad(set_to_none=True)
                loss = source_pair_loss(model, views, clean, noiseless, metadata, gain=arm == "gain")
                losses[arm] = float(loss.detach())
                if not math.isfinite(losses[arm]):
                    raise FloatingPointError(f"Nonfinite source loss for {side}/{arm}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), optim_cfg["gradient_clip"], error_if_nonfinite=True)
                optim.step()
            if step == 0 or (step + 1) % 40 == 0:
                print("SIMULATOR_JOINT_SOURCE_STEP", side, step + 1, losses, flush=True)
    folder = root / side
    for arm, model in models.items():
        with (folder / f"{arm}.pt").open("xb") as stream:
            torch.save(model.state_dict(), stream)
    protocol.write(folder / "simulator-joint-fit.json", dict(
        status="WEIGHTS_FROZEN", commit=rt["code_commit"], side=side, initialization="fresh",
        source_role="U_s", exact_observed_replay=True, required_inputs=["received", "applied_action", "expected_noise_power"],
        source_v_reads=0, source_truth_reads=0, recognizer_reads_for_fit=0, target_reads=0,
        seed=seed, steps=STEPS, batch=BATCH, arms=list(ARMS), physical_packets=int(seen.sum()),
        joint_fit_seconds=perf_counter() - started, peak_mib=torch.cuda.max_memory_allocated() / 2.**20,
        parameter_count=sum(parameter.numel() for parameter in models["gain"].parameters()),
    ))


def load_frozen(folder, commit, side, device):
    fit = protocol.read(folder / "simulator-joint-fit.json")
    expected = dict(status="WEIGHTS_FROZEN", commit=commit, side=side, initialization="fresh",
                    source_role="U_s", exact_observed_replay=True, steps=STEPS, arms=list(ARMS),
                    source_v_reads=0, source_truth_reads=0, recognizer_reads_for_fit=0, target_reads=0)
    if any(fit.get(key) != value for key, value in expected.items()):
        raise ValueError("Expected the completed same-side simulator-conditional fit")
    models = {}
    for arm in ARMS:
        model = SimulatorJointRestorer().to(device).eval()
        model.load_state_dict(torch.load(str(folder / f"{arm}.pt"), weights_only=True, map_location=device))
        models[arm] = model
    return models
