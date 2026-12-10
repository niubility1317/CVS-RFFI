"""Frozen same-packet readouts for the WiSig factorized source screen."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .factorized_iq_restore import shift
from .factorized_iq_study import load_candidates


MODES = ("dura_final", "dura_coarse", "dura_stage1", "received", "delay_reflect",
         "delay_oracle_phase", "delay_oracle_phase_tail", "learned_geometry",
         "same_gate_coarse", "same_gate_stage1", "full")


@torch.no_grad()
def predict(project, out, panel_root):
    from . import adaptive_iq_frontend_study as bench
    from . import conditioned_iq_recovery_identity as identity
    from . import evidence_conditioned_study as io
    from . import packet_dose_ladder as ladder
    from . import parallel_iq_direction as original
    from experiments.pamf_restoration.models import complex_iq, pair

    strong = original.Fork(project, "wisig")
    reader = identity.reader(project, "wisig")
    net = load_candidates(panel_root / "models", "wisig", 2026121281, "native")[0]
    ptr = []
    hook = net.readout.register_forward_hook(lambda _m, _args, y: ptr.append(y.sigmoid()))
    strong.smoke(torch.randn(2, 256, device="cuda:0", dtype=torch.complex64))
    for k in (0, 1):
        source = panel_root / f"panel{k}"
        ids, rx, day = ladder.selection(source, "wisig", k)
        clean = bench.load_npz(source / "clean.npz")["raw"]
        predicts = []
        for scene in bench.SCENES:
            rows = bench.load_npz(source / f"{scene}.npz")
            if not np.array_equal(ids, rows["ids"]):
                raise ValueError("Source probe roster changed")
            partial = []
            for j in range(0, len(ids), 64):
                y = io.arr_tensor(rows["raw"][j:j + 64], "cuda:0")
                x = io.arr_tensor(clean[j:j + 64], "cuda:0")
                _, stage1, final, _, _ = strong(y)
                base_coarse = complex_iq(strong.dura.frozen.coarse(pair(y)))
                ptr.clear()
                st = net(y, details=True)
                p = st.sync_logit.sigmoid()
                aligned = (1 - p) * st.measured + p * shift(st.measured, 24)
                confidence = ptr[0]

                def readback(z):
                    delta = st.action.apply(z) - st.measured
                    ph = st.measured / st.measured.abs().clamp_min(.10)
                    r = (ph.conj() * delta).real * ph
                    a = st.measured + confidence * st.noise_fraction * (.75 * r + .25 * delta)
                    b = aligned + confidence * (z - aligned)
                    return ((1 - p) * a + p * b) * st.scale

                complete = readback(st.stages[-1])
                torch.testing.assert_close(complete, st.restored * st.scale, rtol=2e-5, atol=2e-6)
                timed = y if scene == "clean" else shift(y, 24)
                phase = (timed[:, :-24].conj() * x[:, :-24]).sum(-1, keepdim=True)
                oracle = timed if scene == "clean" else timed * phase / phase.abs().clamp_min(1e-8)
                tail = oracle if scene == "clean" else torch.cat((oracle[:, :-24], x[:, -24:]), -1)
                outputs = (final, base_coarse, stage1, y, timed, oracle, tail, aligned * st.scale,
                           readback(st.coarse), readback(st.stages[0]), complete)
                partial.append(np.asarray(torch.stack([reader(v).argmax(-1) for v in outputs]).tolist()))
            predicts.append(np.concatenate(partial, -1))
        bench.save_npz(out / f"panel{k}.npz", ids=ids, rx=rx, day=day, modes=MODES,
                       scenes=bench.SCENES, predictions=np.stack(predicts))
        print("STAGE_PROBE_FROZEN", k, len(ids), flush=True)
    hook.remove()


def score(project, out, panel_root):
    from . import adaptive_iq_frontend_study as bench
    from . import conditioned_iq_recovery_identity as identity
    from . import packet_dose_ladder as ladder
    from .packet_iq_policy import pair_summary

    panels = []
    for k in (0, 1):
        x = bench.load_npz(out / f"panel{k}.npz")
        ids, rx, day = ladder.selection(panel_root / f"panel{k}", "wisig", k)
        if (tuple(x["scenes"]) != bench.SCENES or tuple(x["modes"]) != MODES
                or x["predictions"].shape != (7, len(MODES), len(ids))
                or any(not np.array_equal(x[key], v) for key, v in zip(("ids", "rx", "day"), (ids, rx, day), strict=True))):
            raise ValueError("Stage probe did not freeze both complete matrices")
        panels.append((ids, rx, x["predictions"]))
    if np.intersect1d(panels[0][0], panels[1][0]).size:
        raise ValueError("Stage probe panels overlap")
    correct = np.concatenate([p == identity.source_truth(project, "wisig", ids, rx)[None, None]
                              for ids, rx, p in panels], -1)
    groups = np.concatenate([p[1] for p in panels])
    base = correct[1:, 0]
    score = {k: dict(correct=correct[:, i].sum(-1).tolist(),
                     practical=pair_summary(correct[1:, i], base, np.ones_like(base), groups))
             for i, k in enumerate(MODES)}
    bench.write_json(out / "probe-score.json", score)
    print("STAGE_PROBE_TRUTH_LAST_COMPLETE", flush=True)


if __name__ == "__main__":
    api = argparse.ArgumentParser(description=__doc__)
    api.add_argument("stage", choices=("predict", "score"))
    api.add_argument("project", type=Path)
    api.add_argument("out", type=Path)
    api.add_argument("panel_root", type=Path)
    a = api.parse_args()
    (predict if a.stage == "predict" else score)(a.project, a.out, a.panel_root)
