"""Same-packet comparisons and independent source truth scoring for C."""

import os

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write

from . import receive_waveform_branch_eval as branch_eval
from . import receive_waveform_branch_train as branch_train
from . import shared_receive_waveform_run as source
from .observation_gain import rms
from .receive_waveform_diagnostics import Identity


VIEWS, CONTROLS = branch_eval.VIEWS, branch_eval.CONTROLS
MODES = {
    "lora": ("b0", "q", "bounded", "withdraw"),
    "wisig": ("front", "free_p1", "free_x1", "free_p2", "free",
              "constrained_p1", "constrained_x1", "constrained_p2", "constrained"),
}
CANDIDATE = {"lora": "withdraw", "wisig": "constrained"}


def metadata(rt, side):
    return dict(status="PREDICTIONS_FROZEN", code_commit=rt["code_commit"], side=side, views=list(VIEWS),
                modes=list(MODES[side]), controls=list(CONTROLS), count=600,
                source_role="V", source_truth_reads=0, target_reads=0)


def summaries(values):
    data = np.concatenate([value.detach().cpu().tolist() for value in values], axis=0)
    if not np.isfinite(data).all():
        raise FloatingPointError("Nonfinite waveform diagnosis")
    return dict(p10_p50_p90=np.quantile(data, [.1, .5, .9], axis=0).tolist(),
                maximum=np.max(data, axis=0).tolist(), mean=np.mean(data, axis=0).tolist())


def lora_waves(models, raw):
    first, a, q = models["bounded"].readout(raw)
    second, b, q_again = models["withdraw"].readout(raw)
    torch.testing.assert_close(q, q_again, atol=0., rtol=0.)
    if not bool(((a >= .5) & (a <= 1.75)).all() & ((b >= 0.) & (b <= 1.75)).all()):
        raise ValueError("The emitted dose does not have its registered bound")
    diagnostics = {"bounded/alpha": a, "withdraw/alpha": b,
                   "withdraw/zero_band_fraction": (b == 0).float().mean(-1),
                   "withdraw/fully_withdrawn": (b == 0).all(-1).float()}
    # Read the six interior chirps separately from the outer two.
    center = slice(raw.shape[-1] // 8, -raw.shape[-1] // 8)
    for name, wave in (("q", q), ("bounded", first), ("withdraw", second)):
        delta = wave - raw
        diagnostics[name + "/edit_rms"] = delta.abs().square().mean(-1).sqrt() / rms(raw).flatten()
        diagnostics[name + "/center_edit_rms"] = delta[..., center].abs().square().mean(-1).sqrt() / rms(raw[..., center]).flatten()
    return (q, first, second), diagnostics


def wisig_waves(models, raw):
    legacy, new = (branch_train.forward_readouts(models[mode], raw, "frozen") for mode in ("free", "constrained"))
    for stage in ("q", "signal"):
        torch.testing.assert_close(legacy[stage], new[stage], atol=0., rtol=0.)
    stats = {}
    for mode, trajectory in (("free", legacy), ("constrained", new)):
        for stage, previous in (("p1", "signal"), ("p2", "x1"), ("x2", "signal")):
            delta = trajectory[stage] - trajectory[previous]
            stats[f"{mode}/{stage}_edit_rms"] = delta.abs().square().mean(-1).sqrt() / rms(raw).flatten()
    return (legacy["signal"], *(legacy[key] for key in ("p1", "x1", "p2", "x2")),
            *(new[key] for key in ("p1", "x1", "p2", "x2"))), stats


@torch.no_grad()
def exact_identity(models, side, iq):
    if side == "lora":
        model = models["withdraw"]
        changed, alpha, q = model.readout(iq)
        if changed.shape != iq.shape or q.shape != iq.shape or not bool(changed.isfinite().all()):
            raise FloatingPointError("Unexpected LoRa waveform or shape")
        from .receive_waveform_c_gain import apply_dose

        basis, _, scale, _ = model.direction_and_features(iq)
        output = apply_dose(iq, basis, torch.zeros_like(alpha), scale)
    else:
        model = models["constrained"]
        y = iq / rms(iq)
        state = model.observation(y)._replace(signal=y, action=Identity(), precision=torch.ones_like(y.real))
        first, final = model.stages(y, state)
        for stage in (first, final):
            torch.testing.assert_close(stage.prior, y, atol=0., rtol=0.)
            torch.testing.assert_close(stage.waveform, y, atol=0., rtol=0.)
        # The identity claim is in the working coordinates. Check the zero residual at each stage exactly.
        return 0.
    torch.testing.assert_close(output, iq, atol=0., rtol=0.)
    return float((output - iq).abs().max())


@torch.no_grad()
def predict(rt, project, root, side, models, historical):
    shared = source.shared
    shared.source_access(rt, project, side)
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    classes = branch_eval._class_count(side)
    ids, rx, day, controls, _ = source.source_panel(project, side)
    if any(not np.array_equal(historical[k], v) for k, v in (("ids", ids), ("rx", rx), ("day", day), ("controls", controls))):
        raise ValueError("C must use the existing B physical and control decision order")
    waves = branch_eval._source_frames(rt, project, side, ids)
    _, _, source_u = source.pairs(project, side)
    identity = exact_identity(models, side, source_u["clean"][:4].cuda())
    del source_u
    matrices, observations = [], {}
    for j, (scene, frame) in enumerate(zip(VIEWS, waves, strict=True)):
        stage_predictions, raw_predictions, measures = [], [], {}
        for raw in frame.split(source.PREDICTION_BATCH[side]):
            raw = raw.cuda()
            raw_predictions.append(branch_eval._classify(reader, raw, classes))
            output, stats = lora_waves(models, raw) if side == "lora" else wisig_waves(models, raw)
            stage_predictions.append([branch_eval._classify(reader, wave, classes) for wave in output])
            for key, value in stats.items():
                measures.setdefault(key, []).append(value)
        if not np.array_equal(np.concatenate(raw_predictions), controls[j, 0]):
            raise ValueError("Raw predictions differ from the registered source F")
        matrix = np.concatenate(stage_predictions, axis=-1)
        if side == "lora":
            old = historical["decisions"][branch_eval.CHECKPOINTS.index(("front", 1280)), j]
            if not np.array_equal(matrix[0], old[0]):
                raise ValueError("Both LoRa dose arms must consume the frozen B0 coarse waveform")
            matrix = np.concatenate((old[1:2], matrix))
        else:
            old = historical["decisions"][branch_eval.CHECKPOINTS.index(("frozen", 1280)), j]
            if not np.array_equal(matrix[:5], old[1:]):
                raise ValueError("WiSig free prior must reproduce B1 readouts")
        observations[scene] = {key: summaries(values) for key, values in measures.items()}
        matrices.append(matrix)
        print("C_SOURCE_PREDICTED", side, scene, len(ids), flush=True)
    folder = root / side
    with (folder / "predictions.npz").open("xb") as stream:
        np.savez(stream, ids=ids, rx=rx, day=day, controls=controls, decisions=np.stack(matrices))
    write(folder / "prediction.json", dict(**metadata(rt, side), identity_max_abs_difference=identity,
          matched_parent_decisions=True, waveform=observations))


def frozen(rt, root, side):
    folder = root / side
    proof = read(folder / "prediction.json")
    if (any(proof.get(key) != value for key, value in metadata(rt, side).items())
            or proof.get("matched_parent_decisions") is not True or proof.get("identity_max_abs_difference") != 0.):
        raise ValueError("Both C predictions require matched parent and identity evidence")
    with np.load(folder / "predictions.npz", allow_pickle=False) as array:
        values = {name: array[name] for name in array.files}
    classes = branch_eval._class_count(side)
    if (values["decisions"].shape != (len(VIEWS), len(MODES[side]), 600)
            or values["controls"].shape != (len(VIEWS), len(CONTROLS), 600)
            or len(np.unique(values["ids"])) != 600
            or any(values[key].min() < 0 or values[key].max() >= classes for key in ("decisions", "controls"))):
        raise ValueError("Expected all registered physical packet prediction columns")
    return proof, values


def retain_repairs(front, free, constrained):
    old_repair = free & ~front
    old_harm = front & ~free
    return dict(free_repairs=int(old_repair.sum()), retained_repairs=int((old_repair & constrained).sum()),
                new_repairs=int((~front & ~free & constrained).sum()),
                free_harms=int(old_harm.sum()), prevented_harms=int((old_harm & constrained).sum()),
                new_harms=int((front & free & ~constrained).sum()))


def result_for_side(side, values, truth, policy):
    rx, tx, day = values["rx"], truth, values["day"]
    draws = source.bootstrap(rx, policy)
    results, problems, paired_difficult = {}, [], []
    for i, scene in enumerate(VIEWS):
        controls = values["controls"][i] == truth
        strong_id = int(controls.sum(axis=1).argmax())
        raw, strong = controls[0], controls[strong_id]
        hits = dict(zip(MODES[side], values["decisions"][i] == truth, strict=True))
        candidate = hits[CANDIDATE[side]]
        tolerance = policy["clean_noninferiority_pp"] if i == 0 else policy["low_view_noninferiority_pp"]
        against_strong = source.paired(candidate, strong, draws)
        if against_strong["delta_pp"] < -tolerance:
            problems.append(f"{scene}/noninferiority")
        cells = {}
        for name, labels in (("rx", rx), ("tx", tx), ("day", day)):
            cells[name] = {}
            for key in np.unique(labels):
                index = labels == key
                delta = source.shared.count_delta(candidate[index], strong[index])
                n = int(index.sum())
                if n >= policy["subgroup_min_packets"] and name != "day" and delta["delta_pp"] < -policy["subgroup_max_drop_pp"]:
                    problems.append(f"{scene}/{name}/{key}")
                cells[name][str(key)] = dict(count=n, **delta)
        comparator = "bounded" if side == "lora" else "free"
        stage = dict(candidate_vs_control=source.paired(candidate, hits[comparator], draws))
        if side == "lora":
            stage["candidate_vs_b0"] = source.paired(candidate, hits["b0"], draws)
        else:
            stage["repair_retention"] = retain_repairs(hits["front"], hits["free"], candidate)
            stage["free_vs_front"] = source.paired(hits["free"], hits["front"], draws)
            stage["candidate_vs_front"] = source.paired(candidate, hits["front"], draws)
        results[scene] = dict(correct={key: int(hit.sum()) for key, hit in hits.items()},
                              controls=dict(zip(CONTROLS, controls.sum(axis=1).tolist(), strict=True)),
                              strongest=CONTROLS[strong_id], candidate_vs_strong=against_strong, subgroups=cells,
                              against_raw={key: source.paired(hit, raw, draws) for key, hit in hits.items()}, **stage)
        if i:
            paired_difficult.append((candidate, raw, strong))
    candidate, raw, strong = (np.stack(rows) for rows in zip(*paired_difficult, strict=True))
    difficult = source.paired(candidate, raw, draws)
    if difficult["ci95_pp"][0] <= 0:
        problems.append("low_scenes/no_confirmed_gain_vs_raw")
    if (raw & ~candidate).sum() > (raw & ~strong).sum():
        problems.append("low_scenes/more_raw_correct_packets_lost")
    return dict(results=results, difficult_vs_raw=difficult, failures=problems, passed=not problems)


def score(rt, project, root):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("Independent scoring only after both C prediction artifacts are fixed")
    matrices = {side: frozen(rt, root, side) for side in CANDIDATE}
    from .unified_inherited_v_truth import source_truth

    passes = {}
    for side, (proof, values) in matrices.items():
        ids, rx, day, controls, cfg = source.source_panel(project, side)
        if any(not np.array_equal(values[key], val) for key, val in (("ids", ids), ("rx", rx), ("day", day), ("controls", controls))):
            raise ValueError("Frozen C matrix differs from the recorded physical packet frame")
        truth = source_truth(project, side, ids, rx)
        result = result_for_side(side, values, truth, cfg["source_screen"])
        passes[side] = result["passed"]
        write(root / side / "scores.json", dict(status="SOURCE_SCORED", source_packets=600, truth_last=True,
              target_reads=0, candidate=CANDIDATE[side], code_commit=rt["code_commit"], waveform=proof["waveform"],
              identity_max_abs_difference=proof["identity_max_abs_difference"], **result))
        print("C_SOURCE_SCORED", side, result["passed"], flush=True)
    return dict(passes=passes, advance=all(passes.values()))
