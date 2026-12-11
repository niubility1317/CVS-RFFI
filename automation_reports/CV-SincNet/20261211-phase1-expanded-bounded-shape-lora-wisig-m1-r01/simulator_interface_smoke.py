"""Check exact simulator supervision on synthetic IQ at both native lengths."""

import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
import torch

from experiments.pamf_lora_main.observation_gain_train import SCENES, simulate_packet
from experiments.pamf_lora_main.prepare_simulator_phase_targets import RF
from experiments.pamf_lora_main.simulator_inversion import real_receive_matrix, stacked_iq
from experiments.pamf_lora_main.simulator_joint_restorer import SimulatorAction
from experiments.pamf_lora_main.source_pair_consistency_study import NATIVE


def relative_error(left, right):
    return float(np.linalg.norm(left - right) / max(np.linalg.norm(right), 1e-14))


def check(side, seed):
    rng = np.random.default_rng(seed)
    length = NATIVE[side][0]
    policy = dict(disturbance_seed=seed + 1, receiver_seed=seed + 2, noise_seed=seed + 3,
                  reference_snr_db=30.)
    variance = 10. ** (-policy["reference_snr_db"] / 10.)
    out = []
    packed_actions = []
    packed_probes = []
    for scene in SCENES:
        for shifted in (False, True):
            samples = rng.normal(size=(4, length)) + 1j * rng.normal(size=(4, length))
            source = lfilter([1.], [1., -.55], samples[0]).astype(np.complex64)
            x, _, received, z, added, action, expected = simulate_packet(
                source, f"{seed}/{scene}/{int(shifted)}", f"{side}-synthetic", scene, shifted,
                *RF[side], policy, oracle=True, native_metadata=True,
            )
            forward = relative_error(action(x), z)
            recombination = max(relative_error(z + n, y) for n, y in zip(added, received, strict=True))
            probe, dual = samples[1:3]
            lhs = float(np.vdot(action(probe), dual).real)
            rhs = float(np.vdot(probe, action.adjoint_iq(dual)).real)
            adjoint = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1.)
            a, b = action.main, action.image
            power = variance * (abs(a)**2 + abs(b)**2)
            pseudovariance = 2 * variance * a * b
            predicted = float(power.mean())
            matrix = real_receive_matrix(action)
            diag_iq = np.asarray(matrix.power(2).sum(axis=0)).ravel().reshape(-1, 2)
            taps = action.propagation.tocoo()
            trace_half = np.bincount(taps.col,
                                     weights=(abs(a[taps.row])**2 + abs(b[taps.row])**2) * abs(taps.data)**2,
                                     minlength=length)
            effective_scalar = relative_error(trace_half, diag_iq.mean(-1))
            normal = action.adjoint_iq(action(probe))
            approx = trace_half * probe
            if max(forward, recombination, adjoint, effective_scalar) > 1e-6:
                raise ValueError(f"{side} {scene}: exact trace agreement failed")
            np.testing.assert_allclose(predicted, expected, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(matrix @ stacked_iq(probe), stacked_iq(action(probe)),
                                       rtol=1e-9, atol=1e-9)
            if scene == "practical_mid_urban":
                packed_actions.append(action)
                packed_probes.append(probe)
            out.append(dict(scene=scene, shifted=shifted, signal_error=forward, recombination=recombination,
                            adjoint_error=adjoint, old_diagonal_trace_error=effective_scalar,
                            per_sample_iq_orientation_p95=float(np.quantile(
                                abs(diag_iq[:, 0] - diag_iq[:, 1]) /
                                np.maximum(diag_iq.sum(-1), 1e-12), .95)),
                            normal_diagonal_approx_error=relative_error(approx, normal),
                            complex_noise_pseudovariance_ratio=float(np.median(abs(pseudovariance) / power))))
    packed = SimulatorAction.pack(packed_actions, "cpu")
    queries = torch.from_numpy(np.stack(packed_probes).astype(np.complex64)).requires_grad_()
    received = packed.apply(queries)
    (.5 * received.abs().square().sum()).backward()
    exact_normal = np.stack([operator.adjoint_iq(operator(q)) for operator, q in
                             zip(packed_actions, queries.detach().numpy(), strict=True)])
    training_gradient_error = relative_error(queries.grad.numpy(), exact_normal)
    if training_gradient_error > 2e-6:
        raise ValueError(f"{side}: packed simulator supervision gradient does not match the normal action")
    return dict(rows=out, training_gradient_error=training_gradient_error)


if __name__ == "__main__":
    torch.set_num_threads(2)
    result = {side: [check(side, seed) for seed in seeds] for side, seeds in
              {"wisig": (1324, 2355), "lora": (3722, 4594)}.items()}
    where = Path(__file__).with_name("simulator-interface-smoke.json")
    where.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for side, seed_results in result.items():
        rows = [r for seed in seed_results for r in seed["rows"]]
        print(side, len(rows), "max exact replay errors",
              max(max(r["signal_error"], r["adjoint_error"], r["recombination"]) for r in rows),
              "packed supervision gradient error", max(seed["training_gradient_error"] for seed in seed_results),
              "normal diagonal relative errors by scene",
              {s: round(float(np.median([r["normal_diagonal_approx_error"] for r in rows if r["scene"] == s])), 4)
               for s in SCENES})
