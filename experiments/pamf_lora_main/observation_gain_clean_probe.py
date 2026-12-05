
"""Isolate the Clean solver in the frozen stronger stage-identity candidate."""

import argparse
import os
from pathlib import Path
import json

import numpy as np
import torch

from experiments.pamf_lora_main import observation_gain_clean_source as protocol
from experiments.pamf_lora_main.observation_gain import load_observation_restorer, rms


RUN = "20261206-diagnostic-clean-solver-lora-wisig-s2026120541-r06"
REF_FIT = "20261205-phase1-observation-gain-lora-wisig-s2026120541-r03"
REF_SCORE = "20261205-phase1-clean-trajectory-lora-wisig-s2026120541-r05"
READOUTS = ("full", "gain_off", "solver_identity", "solver_identity_gain_off", "physics_off",
            "stage1_prior", "stage1_solution", "stage2_prior")
shared = protocol.shared


class IdentityAction:
    @staticmethod
    def apply(wave):
        return wave

    adjoint = apply


@torch.no_grad()
def diagnose(runtime, side):
    rt, project, root, cfg = protocol.spec(runtime)
    state = protocol.read(root / "state.json")
    if rt["run_id"] != REF_SCORE or state.get("status") != "SOURCE_SCORED":
        raise ValueError("Expected the independent frozen Clean trajectory experiment")
    protocol.verify_weights(root, side, rt, cfg)
    shared.prior.base.numerical_policy()
    source, ids, _ = shared.source_access(rt, project, side)
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    panel = project / "runs" / REF_FIT / side / "source-selection.npz"
    with np.load(panel, allow_pickle=False) as index:
        held, fitted, rx = (index[name] for name in ("oracle_ids", "fit_ids", "oracle_rx"))
    if len(held) != 60 or not np.isin(held, ids).all() or np.intersect1d(held, fitted).size:
        raise ValueError("Source-U Clean probe must be disjoint from model fit")
    model = load_observation_restorer(root / side / "clean48" / "model.pt", "cuda")
    raw = shared.source_iq_tensor(protocol.original.packets(source, held, side), "cuda")
    decisions, correction, action_error = [], [], []
    for iq in raw.split(shared.prior.stage.BATCH[side]):
        full = model._restore(iq, reference=iq, capture=True)
        action_error.extend((rms(full.signal_prediction - iq) / rms(iq)).flatten().tolist())
        parts = (full.restored, model._restore(iq, gain_mode="off").restored,
                 model._restore(iq, known_action=IdentityAction()).restored,
                 model._restore(iq, known_action=IdentityAction(), gain_mode="off").restored,
                 model._restore(iq, physics_off=True).restored,
                 full.stages[0].trajectory[1], full.stages[0].trajectory[2], full.stages[1].trajectory[1])
        clean = reader(iq).argmax(-1)
        decisions.append(np.asarray([(reader(value).argmax(-1) == clean).tolist() for value in parts]))
        correction.append(np.asarray([(rms(value - iq) / rms(iq)).flatten().tolist() for value in parts]))
    hit = np.concatenate(decisions, axis=1)
    edits = np.concatenate(correction, axis=1)
    report = {}
    for pos, name in enumerate(READOUTS):
        repaired = int((hit[pos] & ~hit[0]).sum())
        harmed = int((~hit[pos] & hit[0]).sum())
        report[name] = dict(matched=int(hit[pos].sum()), repaired_vs_full=repaired, harmed_vs_full=harmed,
                            edit_rms_p50_p95=np.quantile(edits[pos], [.5, .95]).tolist(),
                            rx={str(key): dict(n=int((rx == key).sum()), matched=int(hit[pos, rx == key].sum()))
                                for key in np.unique(rx)})
    return dict(status="SOURCE_U_PROBE_COMPLETE", side=side, packets=len(held), frozen_source=REF_SCORE,
                source_role="U_s", target_reads=0, source_truth_reads=0, training_updates=0,
                recognition_metric="agreement_with_frozen_clean_prediction",
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                action_identity_error_rms_p50_p95=np.quantile(action_error, [.5, .95]).tolist(), results=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("side", choices=tuple(shared.WIDTH))
    args = parser.parse_args()
    print(json.dumps(diagnose(args.runtime, args.side), allow_nan=False))
