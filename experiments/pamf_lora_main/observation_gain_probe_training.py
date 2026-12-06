"""Same-channel synthetic action targets for the frozen source-U pair pool."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.cric_dura_comparison.io import tensor
from .observation_gain_train import SCENES, simulate_packet


PROBE_SEED = 2026120713
PROBE_KEYS = ("action_probe", "probe_forward_target", "probe_adjoint_target")


def probe_packet(packet, pid, receiver, scene, causal, rf, policy):
    from leo_practical.channel import stable_seed

    clean, reference, observed, signal, _, action = simulate_packet(
        packet, pid, receiver, scene, causal, *rf, policy, oracle=True)
    rng = np.random.default_rng(stable_seed(PROBE_SEED, "receiver-action-probe", str(pid)))
    # Independent unit-power QPSK probes use the same coordinate length as the source packet.
    sign = 2. * rng.integers(0, 2, (2, len(packet)), dtype=np.int8) - 1.
    probe = ((sign[0] + 1j * sign[1]) / np.sqrt(2.)).astype(np.complex64)
    return clean, reference, observed, signal, probe, action(probe).astype(np.complex64), action.adjoint_iq(probe).astype(np.complex64)


def probe_block(packets, ids, rx, scenes, causal, rf, policy):
    rows = (probe_packet(packet, pid, receiver, SCENES[scene], delay, rf, policy)
            for packet, pid, receiver, scene, delay in zip(packets, ids, rx, scenes, causal, strict=True))
    return tuple(np.stack(column) for column in zip(*rows, strict=True))


def build_probes(packets, ids, rx, scenes, causal, rf, policy, release, cache, output):
    """Match the exact original pair waveforms before retaining extra simulated targets."""
    original_keys = ("clean", "reference", "observed", "signal")
    extra = {key: torch.empty_like(cache["clean"]) for key in PROBE_KEYS}
    block = 16
    blocks = range(0, len(ids), block)
    previous = sys.path[:]
    try:
        sys.path[:0] = [str(release), str(Path(release) / "code")]
        with ProcessPoolExecutor(max_workers=policy["workers"], mp_context=multiprocessing.get_context("spawn")) as pool:
            tasks = [pool.submit(probe_block, packets[i:i+block], ids[i:i+block], rx[i:i+block],
                                 scenes[i:i+block], causal[i:i+block], rf, policy) for i in blocks]
            for i, job in zip(blocks, tasks, strict=True):
                stop = min(i + block, len(ids))
                for key, values in zip((*original_keys, *PROBE_KEYS), job.result(), strict=True):
                    value = tensor(values.view(np.float32)).view(torch.complex64)
                    if key in original_keys:
                        if not torch.equal(value, cache[key][i:stop]):
                            raise ValueError(f"Source-U action replay differs from frozen {key} at rows {i}:{stop}")
                    else:
                        if not bool(value.isfinite().all()):
                            raise FloatingPointError("Nonfinite known-action training probe")
                        extra[key][i:stop] = value
                if stop % 512 == 0 or stop == len(ids):
                    print("EXACT_SOURCE_U_ACTION_PROBES", stop, len(ids), flush=True)
    finally:
        sys.path[:] = previous
    with output.open("xb") as stream:
        torch.save(extra, stream)
