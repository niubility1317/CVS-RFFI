"""Train and score local readbacks using fixed same-side source-U noise twins."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .source_pair_consistency_model import (ARMS, CONTEXT, TAIL, ConsistentRestorer,
                                            one_loss, power, training_loss)
from .channel_phase_transport_iq_model import (ARMS as TRANSPORT_ARMS, HOP as PHASE_HOP, PHASE_SOURCE,
                                                TransportRestorer, phase_loss)
from .phase_trajectory_iq_model import (ARMS as TRAJECTORY_ARMS, TrajectoryRestorer, trajectory_loss)
from .trace_coupled_iq_model import ARMS as TRACE_ARMS, TraceRestorer, trace_loss, training_loss as trace_training
from .trace_dose_iq_model import ARMS as DOSE_ARMS, DoseRestorer, dose_loss, training_loss as dose_training
from .structure_projected_iq_model import (ARMS as STRUCTURE_ARMS, StructureRestorer, structure_loss,
                                            training_loss as structure_training)
from .cross_window_iq_model import (ARMS as PEER_ARMS, CrossWindowRestorer, peer_loss,
                                     training_loss as peer_training)
from .replay_guided_solver import (ARMS as REPLAY_ARMS, REPLAY_SOURCE, ReplayRestorer, replay_loss,
                                   training_loss as replay_training)
from .receiver_transport_iq_model import (ARMS as NATIVE_WRITE_ARMS, ReceiverTransportRestorer,
                                          training_loss as native_write_training)
from .clean_effect_iq_model import (ARMS as CLEAN_EFFECT_ARMS, CleanEffectRestorer, clean_effect_loss,
                                    training_loss as clean_effect_training)
from .shape_preserving_cg import (ARMS as SHAPE_ARMS, PhaseScaledGain, ShapeRestorer, shape_loss,
                                  training_loss as shape_training)
from .bounded_shape_recovery import (ARMS as BOUNDED_ARMS, BoundedRestorer, recovery_loss,
                                      training_loss as bounded_training)
from .simulator_supervised_iq import (ARMS as SIMULATOR_ARMS, CURVATURE_SOURCE, SimulatorSupervisedRestorer,
                                      supervised_loss, training_loss as simulator_training)
from .repeated_practical_recovery import (ARMS as REPEATED_ARMS, PROVENANCE as REPEATED_SOURCE, Alternate,
                                          RepeatedPracticalRestorer, training_loss as repeated_training)
from .spectral_precision_iq_model import (ARMS as PRECISION_ARMS, SpectralPrecisionRestorer,
                                          spectral_loss, training_loss as precision_training)
from .trace_dose_iq_model import WINDOW as REPLAY_WINDOW
from .factorized_iq_restore import blocks
from .factorized_iq_study import bank as original_bank
from .supported_iq_model import solve
from .overlap_innovation_iq_model import (ARMS as OVERLAP_ARMS, GAIN_ARMS as OVERLAP_GAIN_ARMS,
                                          OverlapRestorer,
                                          readout_loss as overlap_readout_loss,
                                          training_loss as overlap_train_loss)
from .aperture_gauge_iq_model import (ARMS as GAUGE_ARMS, GaugeRestorer, canonical_probes,
                                      scoring_loss as gauge_scoring_loss, training_loss as gauge_train_loss)
from .hard_aperture_iq_model import (ARMS as HARD_ARMS, ApertureRestorer, aperture_loss,
                                    training_loss as aperture_train_loss)
from .shared_basis_iq_model import (ARMS as BASIS_ARMS, SUPPORT_ARMS, BRANCHES, BasisRestorer, basis_loss,
                                    same_dose_readouts, training_loss as basis_train_loss)


PAIR_RUN = "20261206-phase1-expanded-source-lora-wisig-s2026120541-r60"
PROBE_RUN = "20261206-phase1-shared-operator-probes-lora-wisig-s2026120541-r105"
SOLVER_ARMS = (REPLAY_ARMS + NATIVE_WRITE_ARMS + CLEAN_EFFECT_ARMS + SHAPE_ARMS + BOUNDED_ARMS
               + SIMULATOR_ARMS + REPEATED_ARMS + PRECISION_ARMS)
PHASE_ARMS = TRANSPORT_ARMS + TRAJECTORY_ARMS + TRACE_ARMS + DOSE_ARMS + STRUCTURE_ARMS + PEER_ARMS + SOLVER_ARMS
OVERLAP_FAMILIES = (OVERLAP_ARMS, OVERLAP_GAIN_ARMS, TRANSPORT_ARMS, TRAJECTORY_ARMS, TRACE_ARMS, DOSE_ARMS,
                    STRUCTURE_ARMS, PEER_ARMS, REPLAY_ARMS, NATIVE_WRITE_ARMS, CLEAN_EFFECT_ARMS,
                    SHAPE_ARMS, BOUNDED_ARMS, SIMULATOR_ARMS, REPEATED_ARMS, PRECISION_ARMS)
PROBE_KEYS = ("action_probe", "probe_forward_target", "probe_adjoint_target")
MODEL_SEED = 2026121321
NATIVE = {"wisig": (256, 24), "lora": (8192, 0)}
EXTENDED_PER_CELL = 1080
def aperture_diagnostics(side, arms):
    return side == "wisig" and arms in (GAUGE_ARMS, HARD_ARMS)


def modes(arms, side):
    names = ("strong", "raw", *arms, *(f"{name}_measured" for name in arms))
    if arms == HARD_ARMS:
        names = (*names, *(f"{name}_stage1" for name in arms))
    if arms == BASIS_ARMS:
        names = (*names, "basis_original", *(f"basis_forced_{name}" for name in BRANCHES))
        if side == "wisig":
            names = (*names, *(f"{name}_anchor" for name in arms))
    if arms == SUPPORT_ARMS:
        names = (*names, *(f"{name}_observed_support" for name in arms))
    if arms in (SIMULATOR_ARMS, REPEATED_ARMS, PRECISION_ARMS):
        names = (*names, *(f"{name}_center" for name in arms), *(f"{name}_inverse" for name in arms))
    elif arms == BOUNDED_ARMS:
        names = (*names, *(f"{name}_center" for name in arms),
                 "expanded_shape_local_fixed003", "bounded_cg_quarter", "bounded_cg_bands_cg_matched",
                 "expanded_shape_local_fixed012", "bounded_cg_at_cap", "bounded_cg_bands_band_matched")
    elif arms == SHAPE_ARMS:
        names = (*names, *(f"{name}_center" for name in arms),
                 *(f"{name}_fixed003" for name in arms[:2]), "shape_coarse_cg_coarse_matched",
                 *(f"{name}_fixed012" for name in arms[:2]), "shape_coarse_cg_cg_matched")
    elif arms == CLEAN_EFFECT_ARMS:
        names = (*names, *(f"{name}_center" for name in arms),
                 *(f"{name}_fixed003" for name in arms), *(f"{name}_fixed012" for name in arms))
    elif arms == NATIVE_WRITE_ARMS:
        names = (*names, *(f"{name}_center" for name in arms),
                 *(f"{name}_matched_radial" for name in arms), *(f"{name}_matched_full" for name in arms))
    elif arms == REPLAY_ARMS:
        names = (*names, *(f"{name}_center" for name in arms), *(f"{name}_first_cg" for name in arms),
                 *(f"{name}_inverse" for name in arms))
    elif arms == PEER_ARMS:
        names = (*names, *(f"{name}_center" for name in arms), *(f"{name}_local_matched" for name in arms),
                 *(f"{name}_peer_matched" for name in arms))
    elif arms == STRUCTURE_ARMS:
        names = (*names, *(f"{name}_advanced" for name in arms),
                 *(f"{name}_filled" for name in arms), *(f"{name}_center" for name in arms),
                 "coherent_matched_radial", "coherent_matched_phase")
    elif arms == DOSE_ARMS:
        names = (*names, *(f"{name}_center" for name in arms), *(f"{name}_radial" for name in arms),
                 *(f"{name}_unguarded" for name in arms))
    elif arms == TRACE_ARMS:
        names = (*names, *(f"{name}_anchor" for name in arms), *(f"{name}_unguarded" for name in arms))
    elif arms in OVERLAP_FAMILIES:
        names = (*names, *(f"{name}_first" for name in arms), *(f"{name}_unguarded" for name in arms))
    if arms == OVERLAP_GAIN_ARMS:
        names = (*names, *(f"{name}_counterfactual" for name in arms))
    if aperture_diagnostics(side, arms):
        names = (*names, *(f"{name}_anchor" for name in arms), *(f"{name}_no_tail" for name in arms))
    return names


def model_for(arm, side, *, shared_geometry=False):
    if arm == PRECISION_ARMS[0]:
        return BoundedRestorer(BOUNDED_ARMS[1])
    if arm in PRECISION_ARMS[1:]:
        return SpectralPrecisionRestorer(arm)
    if arm in REPEATED_ARMS:
        return RepeatedPracticalRestorer(arm)
    if arm in SIMULATOR_ARMS:
        return SimulatorSupervisedRestorer(arm)
    if arm == BOUNDED_ARMS[0]:
        return ShapeRestorer(SHAPE_ARMS[1])
    if arm in BOUNDED_ARMS[1:]:
        return BoundedRestorer(arm)
    if arm == SHAPE_ARMS[0]:
        return PhaseScaledGain()
    if arm in SHAPE_ARMS[1:]:
        return ShapeRestorer(arm)
    if arm in CLEAN_EFFECT_ARMS:
        return CleanEffectRestorer(arm)
    if arm in NATIVE_WRITE_ARMS:
        return ReceiverTransportRestorer(arm)
    if arm in REPLAY_ARMS:
        return ReplayRestorer(arm)
    if arm in PEER_ARMS:
        return CrossWindowRestorer(arm)
    if arm in STRUCTURE_ARMS:
        return StructureRestorer(arm)
    if arm in DOSE_ARMS:
        return DoseRestorer(arm)
    if arm in TRACE_ARMS:
        return TraceRestorer(arm)
    if arm in TRAJECTORY_ARMS:
        return TrajectoryRestorer(arm)
    if arm in TRANSPORT_ARMS:
        return TransportRestorer(arm)
    if arm in OVERLAP_ARMS + OVERLAP_GAIN_ARMS:
        return OverlapRestorer(arm)
    if arm in GAUGE_ARMS:
        return GaugeRestorer(arm, NATIVE[side][1])
    if arm in HARD_ARMS:
        return ApertureRestorer(arm, NATIVE[side][1])
    if arm in BASIS_ARMS + SUPPORT_ARMS:
        return BasisRestorer(arm, 24 if shared_geometry else NATIVE[side][1], shared_geometry=shared_geometry)
    return ConsistentRestorer(arm, NATIVE[side][1])


def transport_readout(model, state, observed, clean, reference, signal, active, probes, ends, *,
                      delay_target, phase_rate):
    loss = overlap_readout_loss(model, state, observed, clean, reference, signal, active, probes, ends,
                                delay_target=delay_target)
    if isinstance(model, TrajectoryRestorer):
        return loss + trajectory_loss(state.framing, phase_rate, active)
    return loss + .18 * phase_loss(state.framing, phase_rate, active)


def transport_training(model, observed, _second, clean, reference, signal, active, p, ap, ah, ends, *,
                       teacher_fraction=0., **labels):
    supervision = None
    if teacher_fraction > 0.:
        supervision = (labels["phase_rate"] * active[:, None], teacher_fraction)
    state = model(observed, details=True, supervision=supervision)
    return transport_readout(model, state, observed, clean, reference, signal, active, (p, ap, ah), ends, **labels)


def fit_loss(arm):
    if arm in PRECISION_ARMS:
        return precision_training
    if arm in REPEATED_ARMS:
        return repeated_training
    if arm in SIMULATOR_ARMS:
        return simulator_training
    if arm in BOUNDED_ARMS:
        return bounded_training
    if arm in SHAPE_ARMS:
        return shape_training
    if arm in CLEAN_EFFECT_ARMS:
        return clean_effect_training
    if arm in NATIVE_WRITE_ARMS:
        return native_write_training
    if arm in REPLAY_ARMS:
        return replay_training
    if arm in PEER_ARMS:
        return peer_training
    if arm in STRUCTURE_ARMS:
        return structure_training
    if arm in DOSE_ARMS:
        return dose_training
    if arm in TRACE_ARMS:
        return trace_training
    if arm in PHASE_ARMS:
        return transport_training
    if arm in OVERLAP_ARMS + OVERLAP_GAIN_ARMS:
        return overlap_train_loss
    if arm in GAUGE_ARMS:
        return gauge_train_loss
    if arm in HARD_ARMS:
        return aperture_train_loss
    if arm in BASIS_ARMS + SUPPORT_ARMS:
        return basis_train_loss
    return training_loss


def bank(project, side):
    data, use, held = original_bank(project, side)
    source = project / "runs" / PROBE_RUN
    state = json.loads((source / "state.json").read_text("utf-8"))
    if (state["status"], state["target_reads"]) != ("SOURCE_SCORED", 0):
        raise ValueError("Expected original same-side exact operator probes")
    proof = json.loads((source / side / "probe-prepare.json").read_text("utf-8"))
    expected = dict(status="READY", source_role="U_s", exact_waveform_replay=True,
                    count=len(data["clean"]), seed=2026120713, source_pool=PAIR_RUN, target_reads=0)
    if proof != expected:
        raise ValueError("Operator targets must be exact replays of the same ordered source IQ")
    probes = torch.load(str(source / side / "operator-probes.pt"), map_location="cpu",
                        mmap=True, weights_only=True)
    if set(probes) != set(PROBE_KEYS) or any(v.shape != data["clean"].shape for v in probes.values()):
        raise ValueError("Probe cache must match the same-side frozen IQ grid")
    return dict(data, **probes), use, held


def covered_indices(project, side, causal, original_held, *, shared_geometry=False, expanded_source=False):
    if side != "wisig" and not shared_geometry:
        raise ValueError("Matched geometry experiment is defined for WiSig")
    path = project / "runs" / PAIR_RUN / side / "expanded_selection.npz"
    with np.load(path, allow_pickle=False) as source:
        rx = source["fit_rx"]
    causal = causal.bool()
    absent = torch.where(~causal)[0]
    audit = absent[torch.randperm(len(absent), generator=torch.Generator().manual_seed(691438))[:len(original_held)]]
    excluded = torch.cat((original_held, audit)).tolist()
    eligible = np.ones(len(rx), dtype=bool)
    eligible[excluded] = False
    rng = np.random.default_rng(2026121358)
    expansion_rng = np.random.default_rng(2026122449) if expanded_source else None
    fitting, held = [], []
    delay = np.asarray(causal.tolist(), dtype=bool)
    for receiver in np.unique(rx):
        for state in (False, True):
            candidates = np.flatnonzero(eligible & (rx == receiver) & (delay == state))
            chosen = rng.choice(candidates, 603 + 36, replace=False)
            fitting.extend(chosen[:603].tolist())
            held.extend(chosen[603:].tolist())
            if expansion_rng is not None:
                available = np.setdiff1d(candidates, chosen, assume_unique=True)
                extra = expansion_rng.choice(available, EXTENDED_PER_CELL - 603, replace=False)
                fitting.extend(extra.tolist())
    return torch.tensor(fitting), torch.tensor(held)


def attach_phase_targets(data, folder, side, use, held):
    bank = torch.load(folder / "phase_targets.pt", weights_only=True, map_location="cpu")
    expected = torch.cat((use, held)).sort().values
    labels = bank["phase_rate"]
    if ((bank["side"], bank["source"], bank["provenance"]) != (side, PAIR_RUN, PHASE_SOURCE)
            or not torch.equal(bank["indices"], expected)
            or labels.shape != (len(expected), data["clean"].shape[-1] // PHASE_HOP)
            or not bool(labels.isfinite().all())):
        raise ValueError("Invalid same-side exact practical simulator targets")
    rates = torch.full((len(data["clean"]), labels.shape[-1]), float("nan"), dtype=torch.float32)
    rates[expected] = labels
    return dict(data, phase_rate=rates)


def attach_normal_targets(data, folder, side, use, held):
    saved = torch.load(str(folder / "normal_targets.pt"), mmap=True, weights_only=True, map_location="cpu")
    expected = torch.cat((use, held)).sort().values
    length = data["clean"].shape[-1]
    if ((saved["side"], saved["source"], saved["provenance"]) != (side, PAIR_RUN, REPLAY_SOURCE)
            or not torch.equal(saved["indices"], expected)
            or saved["exact_push"].shape != (len(expected), length)
            or saved["exact_leverage"].shape != (len(expected), length // REPLAY_WINDOW)):
        raise ValueError("Invalid exact same-side normal-equation targets")
    mapping = torch.full((len(data["clean"]),), -1, dtype=torch.long)
    mapping[expected] = torch.arange(len(expected))
    return dict(data, exact_push=saved["exact_push"], exact_leverage=saved["exact_leverage"], normal_rows=mapping)


def attach_curvature_targets(data, folder, side, use, held):
    saved = torch.load(str(folder / "curvature_targets.pt"), mmap=True, weights_only=True, map_location="cpu")
    if ((saved["side"], saved["source"], saved["curvature_source"]) != (side, PAIR_RUN, CURVATURE_SOURCE)
            or not torch.equal(saved["indices"], torch.cat((use, held)).sort().values)
            or saved["exact_response"].dtype != torch.complex64
            or saved["exact_response"].shape != data["exact_push"].shape
            or not torch.equal(data["exact_push"], saved["exact_push"])):
        raise ValueError("Mismatched row, gauge, or direction in the exact normal response")
    return dict(data, exact_response=saved["exact_response"])


def attach_repeated_observation(data, folder, side, use, held):
    saved = torch.load(str(folder / "repeated.pt"), mmap=True, weights_only=True, map_location="cpu")
    width = data["clean"].shape[-1]
    n = len(use) + len(held)
    if ((saved["side"], saved["source"], saved["provenance"]) != (side, PAIR_RUN, REPEATED_SOURCE)
            or not torch.equal(saved["rows"], torch.cat((use, held)).sort().values)
            or not torch.equal(saved["fit"], use)
            or not torch.equal(saved["held"], held)
            or saved["observed"].shape != (n, 2, width)
            or saved["signal"].shape != (n, width)
            or saved["gauge"].shape != (n,)
            or saved["phase_rate"].shape != (n, width // PHASE_HOP)
            or saved["exact_push"].shape != (n, width)
            or saved["exact_leverage"].shape != (n, width // REPLAY_WINDOW)):
        raise ValueError("Wrong same-packet repeated practical archive")
    return dict(data, repeated=saved)


def repeated_batch(data, indices, draw, active, device, labels):
    repeated = data["repeated"]
    indices_replayed = data["normal_rows"][indices]
    clean = data["clean"][indices]
    flags = active[:, None]
    observations = torch.where(flags, repeated["observed"][indices_replayed, draw], clean)
    ref = torch.where(flags, repeated["gauge"][indices_replayed, None] * clean, clean)
    signal = torch.where(flags, repeated["signal"][indices_replayed], clean)
    alternate_labels = dict(delay_target=labels["delay_target"],
                            phase_rate=repeated["phase_rate"][indices_replayed].to(device),
                            exact_push=repeated["exact_push"][indices_replayed].to(device),
                            exact_leverage=(flags * repeated["exact_leverage"][indices_replayed]).to(device))
    return Alternate(observations.to(device), ref.to(device), signal.to(device), alternate_labels)


def delay_labels(data, indices, active, device, covered):
    if covered:
        result = {"delay_target": (data["causal"][indices].bool() & active).to(device)}
        if "phase_rate" in data:
            result["phase_rate"] = data["phase_rate"][indices].to(device)
        if "normal_rows" in data:
            rows = data["normal_rows"][indices]
            if bool((rows < 0).any()):
                raise ValueError("Unregistered exact solver row")
            result["exact_push"] = data["exact_push"][rows].to(device)
            result["exact_leverage"] = (data["exact_leverage"][rows] * active[:, None]).to(device)
            if "exact_response" in data:
                result["exact_response"] = data["exact_response"][rows].to(device)
        return result
    return {}


def batch_data(data, ix, draw, active, device, ends):
    clean = data["clean"][ix]
    y = torch.where(active[:, None], data["observed"][ix, draw], clean)
    second = torch.where(active[:, None], data["observed"][ix, 1 - draw], clean)
    signal = torch.where(active[:, None], data["signal"][ix], clean)
    reference = torch.where(active[:, None], data["reference"][ix], clean)
    probe = tuple(data[key][ix] for key in PROBE_KEYS)
    return (v.to(device) for v in (y, second, clean, reference, signal, active, *probe, ends))


@torch.no_grad()
def validate(model, data, held, batch, device, *, covered=False):
    model.eval()
    values = torch.zeros(3, device=device)
    for ix in held.split(batch):
        for view in range(3):
            draw = torch.full_like(ix, min(view, 1))
            active = torch.full((len(ix),), view != 2, dtype=torch.bool)
            ends = CONTEXT + (ix * 43).remainder(data["clean"].shape[-1] - TAIL - CONTEXT)
            y, _, clean, ref, signal, flags, probe, forward, adjoint, dur = batch_data(
                data, ix, draw, active, device, ends)
            readout_loss = one_loss
            if isinstance(model, SimulatorSupervisedRestorer):
                readout_loss = supervised_loss
            elif isinstance(model, BoundedRestorer):
                readout_loss = recovery_loss
            elif isinstance(model, PhaseScaledGain):
                readout_loss = shape_loss
            elif isinstance(model, CleanEffectRestorer):
                readout_loss = clean_effect_loss
            elif isinstance(model, ReplayRestorer):
                readout_loss = replay_loss
            elif isinstance(model, CrossWindowRestorer):
                readout_loss = peer_loss
            elif isinstance(model, StructureRestorer):
                readout_loss = structure_loss
            elif isinstance(model, DoseRestorer):
                readout_loss = dose_loss
            elif isinstance(model, TraceRestorer):
                readout_loss = trace_loss
            elif isinstance(model, TransportRestorer):
                readout_loss = transport_readout
            elif isinstance(model, OverlapRestorer):
                readout_loss = overlap_readout_loss
            elif isinstance(model, GaugeRestorer):
                readout_loss = gauge_scoring_loss
            elif isinstance(model, ApertureRestorer):
                readout_loss = aperture_loss
            elif isinstance(model, BasisRestorer):
                readout_loss = basis_loss
            loss = readout_loss(model, model(y, details=True), y, clean, ref, signal, flags,
                            (probe, forward, adjoint), dur, **delay_labels(data, ix, active, device, covered))
            values[view] += loss * len(ix)
    return (values / len(held)).tolist()


class SourceViewSweep:
    """Expose each same-side physical row as both noise draws and as clean."""

    def __init__(self, n, sampler):
        self.n = n
        self.sampler = sampler
        self.views = 3 * n
        self.order = torch.randperm(self.views, generator=sampler)
        self.position = 0
        self.seen = torch.zeros(self.views, dtype=torch.bool)

    def take(self, batch):
        first = self.order[self.position:self.position + batch]
        if len(first) < batch:
            self.order = torch.randperm(self.views, generator=self.sampler)
            end = batch - len(first)
            chosen = torch.cat((first, self.order[:end]))
            self.position = end
        else:
            chosen = first
            self.position += batch
        self.seen[chosen] = True
        view = chosen // self.n
        return chosen % self.n, view.clamp_max(1), view < 2


def fit(project, side, out, arm, seed, steps, batch, *, covered=False, full_coverage=False, shared_geometry=False,
        expanded_source=False):
    if out.exists():
        raise FileExistsError(out)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda:0"
    data, use, held = bank(project, side)
    if covered or shared_geometry:
        use, held = covered_indices(project, side, data["causal"], held, shared_geometry=shared_geometry,
                                    expanded_source=expanded_source)
        print("GEOMETRY_COVERED", side, len(use), len(held), int(data["causal"][use].sum()), flush=True)
    if arm in PHASE_ARMS:
        data = attach_phase_targets(data, out.parents[2], side, use, held)
        print("CONSISTENT_PHASE_SUPERVISION", side, PHASE_SOURCE, len(use), len(held), flush=True)
    if arm in SOLVER_ARMS:
        data = attach_normal_targets(data, out.parents[2], side, use, held)
        print("CONSISTENT_EXACT_NORMAL_SUPERVISION", side, REPLAY_SOURCE, len(use), len(held), flush=True)
    if arm == SIMULATOR_ARMS[2]:
        data = attach_curvature_targets(data, out.parents[2], side, use, held)
        print("CONSISTENT_CURVATURE_SUPERVISION", side, CURVATURE_SOURCE, len(use), len(held), flush=True)
    if arm in REPEATED_ARMS:
        data = attach_repeated_observation(data, out.parents[2], side, use, held)
        print("CONSISTENT_INDEPENDENT_PRACTICAL", side, REPEATED_SOURCE, len(use), len(held), flush=True)
    model = model_for(arm, side, shared_geometry=shared_geometry).to(device)
    batch_loss = fit_loss(arm)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0005)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00015)
    sampler = torch.Generator().manual_seed(seed + 311)
    sweep = SourceViewSweep(len(use), sampler) if full_coverage else None
    if sweep is not None and (batch > sweep.views or steps * batch < sweep.views):
        raise ValueError("Training budget does not complete a physical packet sweep")
    best = float("inf")
    params = sum(p.numel() for p in model.parameters())
    print("CONSISTENT_RANDOM_INIT", side, arm, seed, params, flush=True)
    for step in range(1, steps + 1):
        model.train()
        if sweep is None:
            index = use[torch.randint(len(use), (batch,), generator=sampler)]
            draw = torch.randint(2, (batch,), generator=sampler)
            active = torch.rand(batch, generator=sampler) > .27
        else:
            local, draw, active = sweep.take(batch)
            index = use[local]
        ends = torch.randint(CONTEXT, data["clean"].shape[-1] - TAIL, (batch,), generator=sampler)
        labels = delay_labels(data, index, active, device, covered or shared_geometry)
        if arm in REPEATED_ARMS:
            labels["alternate"] = repeated_batch(data, index, draw, active, device, labels)
        if arm == TRAJECTORY_ARMS[1]:
            labels["teacher_fraction"] = .60 * max(0., 1. - (step - 1) / (.40 * steps))
        loss = batch_loss(model, *batch_data(data, index, draw, active, device, ends), **labels)
        if not bool(loss.isfinite()):
            raise FloatingPointError("Nonfinite end-to-end source training loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
        opt.step()
        lr.step()
        if step == 1 or step % 100 == 0:
            print("CONSISTENT_STEP", side, arm, step, float(loss.detach()), float(grad), flush=True)
        if step in (1, steps) or step % 800 == 0:
            value = validate(model, data, held, batch, device, covered=covered or shared_geometry)
            print("CONSISTENT_VALID", side, arm, step, value, flush=True)
            cost = .5 * (value[0] + value[1]) + .55 * value[2]
            blind_ready = arm != TRAJECTORY_ARMS[1] or step > .40 * steps
            if blind_ready and cost < best and (sweep is None or step * batch >= sweep.views):
                best, selected, best_value = cost, step, value
                weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    seen = None if sweep is None else sweep.seen.reshape(3, len(use)).sum(-1).tolist()
    if seen is not None:
        print("SOURCE_VIEW_SWEEP", side, arm, seen, flush=True)
    with out.open("xb") as stream:
        torch.save(dict(side=side, arm=arm, seed=seed, step=selected, steps=steps, source=PAIR_RUN, probes=PROBE_RUN,
                        initialization="random_only", fit=len(use), held=len(held), params=params,
                        source_cost=best_value, geometry_covered=covered, full_coverage=full_coverage,
                        distinct_views=seen, shared_geometry=shared_geometry, expanded_source=expanded_source,
                        phase_supervision=PHASE_SOURCE if arm in PHASE_ARMS else None,
                        normal_supervision=REPLAY_SOURCE if arm in SOLVER_ARMS else None,
                        phase_curriculum_steps=int(.40 * steps) if arm == TRAJECTORY_ARMS[1] else 0,
                        state=weights), stream)
    print("CONSISTENT_FROZEN", side, arm, selected, flush=True)


def smoke(arms):
    torch.set_num_threads(2)
    for side, (n, _) in NATIVE.items():
        y = torch.randn(2, n, dtype=torch.complex64)
        x = torch.randn_like(y)
        u = torch.randn_like(y)
        active = torch.tensor([True, False])
        ends = torch.tensor([72, 128])
        for arm in arms:
            model = model_for(arm, side)
            batch_loss = fit_loss(arm)
            labels = {"delay_target": active} if arm in OVERLAP_ARMS + OVERLAP_GAIN_ARMS + PHASE_ARMS else {}
            if arm in PHASE_ARMS:
                labels["phase_rate"] = torch.zeros(2, n // PHASE_HOP)
            if arm in SOLVER_ARMS:
                labels["exact_push"] = u
                labels["exact_leverage"] = torch.zeros(2, n // REPLAY_WINDOW)
            if arm == SIMULATOR_ARMS[2]:
                labels["exact_response"] = x
            if arm in REPEATED_ARMS:
                labels["alternate"] = Alternate(.97 * y + .03 * u, x, x, dict(labels))
            loss = batch_loss(model, y, .96 * y + .04 * u, x, x, x, active, u, y, x, ends, **labels)
            if not bool(loss.isfinite()):
                raise RuntimeError("Nonfinite source smoke")
            loss.backward()
            for name, p in model.named_parameters():
                if p.grad is None or not bool(p.grad.isfinite().all()):
                    raise RuntimeError(f"Nonfinite gradient {arm}/{side}/{name}")
            st = model(y, details=True)
            a = st.raw.action
            torch.testing.assert_close((a.apply(y).conj() * x).sum().real,
                                       (y.conj() * a.adjoint(x)).sum().real, atol=.002, rtol=.0001)
            torch.testing.assert_close(model(y), st.final * st.raw.scale)
        q = torch.polar(torch.ones_like(y.real[:, :1]), torch.full_like(y.real[:, :1], .63))
        probe, ap, ah = canonical_probes(x, x * q, y, st.raw.action.apply(y), st.raw.action.adjoint(x))
        torch.testing.assert_close(st.raw.action.apply(q * probe), ap, atol=1e-5, rtol=1e-5)
        a = (ap.conj() * x).sum().real
        b = (probe.conj() * ah).sum().real
        torch.testing.assert_close(a, b, atol=.001, rtol=.0001)
        weights = torch.ones_like(y.real)
        weights[:, :24] = 0
        weights.requires_grad_()
        precision = torch.ones_like(y.real).unflatten(-1, (-1, min(n, 1024)))
        test = solve(st.raw.action, y, x, x + .1 * y, torch.full_like(weights[:, :1], .4),
                     weights, torch.ones_like(weights), precision, None)
        test.abs().square().mean().backward()
        if not bool(weights.grad.isfinite().all()):
            raise RuntimeError("Zero observation weights must have finite fitting derivatives")
    print("CONSISTENT_FULL_GRADIENT_AND_RECEIVE_ADJOINT_PASS", torch.__version__, flush=True)


def load_candidates(folder, side, seed, arms, *, covered=False, full_coverage=False, shared_geometry=False,
                    expanded_source=False, device="cuda"):
    result = []
    for arm in arms:
        raw = torch.load(folder / arm / "final.pt", map_location="cpu", weights_only=True)
        if (raw.get("geometry_covered", False) != covered or raw.get("full_coverage", False) != full_coverage
                or raw.get("shared_geometry", False) != shared_geometry
                or raw.get("expanded_source", False) != expanded_source):
            raise ValueError("Frozen sample distribution differs from the comparison")
        if (raw["side"], raw["arm"], raw["seed"], raw["initialization"], raw["source"], raw["probes"]) != (
                side, arm, seed, "random_only", PAIR_RUN, PROBE_RUN):
            raise ValueError("Wrong frozen same-side random checkpoint")
        if arm in PHASE_ARMS and raw.get("phase_supervision") != PHASE_SOURCE:
            raise ValueError("Checkpoint does not contain the registered training-only phase provenance")
        if arm in SOLVER_ARMS and raw.get("normal_supervision") != REPLAY_SOURCE:
            raise ValueError("Checkpoint does not contain the registered training-only normal targets")
        model = model_for(arm, side, shared_geometry=shared_geometry).to(device).eval()
        model.load_state_dict(raw["state"], strict=True)
        result.append(model)
    return result


@torch.no_grad()
def predict(project, side, out, weights, batch, panel, seed, arms, *,
            covered=False, full_coverage=False, shared_geometry=False, expanded_source=False):
    from . import adaptive_iq_frontend_study as bench
    from . import conditioned_iq_recovery_identity as identity
    from . import evidence_conditioned_study as io
    from . import packet_dose_ladder as ladder
    from . import parallel_iq_direction as original

    strong = original.Fork(project, side)
    reader = identity.reader(project, side)
    models = load_candidates(weights, side, seed, arms, covered=covered, full_coverage=full_coverage,
                             shared_geometry=shared_geometry, expanded_source=expanded_source)
    probe = torch.randn(2, NATIVE[side][0], device="cuda:0", dtype=torch.complex64)
    strong.smoke(probe)
    for model in models:
        logits = reader(model(probe))
        if logits.shape != (2, identity.CLASSES_PER_SIDE[side]) or not bool(logits.isfinite().all()):
            raise ValueError("Frozen recognizer and scratch checkpoint smoke failed")
    print("CONSISTENT_REAL_CHECKPOINT_NO_QUERY_PASS", side, panel, flush=True)
    ids, rx, day = ladder.selection(out, side, panel)
    ref = bench.load_npz(out / "clean.npz")["raw"]
    scores, wave, choices = [], [], []
    for scene in bench.SCENES:
        x = bench.load_npz(out / f"{scene}.npz")
        if (str(x["side"]) != side or str(x["scene"]) != scene
                or any(not np.array_equal(x[key], v) for key, v in zip(("ids", "rx", "day"), (ids, rx, day), strict=True))):
            raise ValueError("Source view changed registered packet order")
        rows, metrics, branch_rows = [], [], []
        for j in range(0, len(ids), batch):
            y = io.arr_tensor(x["raw"][j:j + batch], "cuda:0")
            clean = io.arr_tensor(ref[j:j + batch], "cuda:0")
            states = [model(y, details=True) for model in models]
            outputs = [strong(y)[2], y, *(s.final * s.raw.scale for s in states),
                       *(s.measured * s.raw.scale for s in states)]
            if arms == HARD_ARMS:
                outputs.extend(s.candidate * s.raw.scale for s in states)
            if arms == BASIS_ARMS:
                ranked = states[1]
                branch_rows.append(np.asarray(torch.stack([s.logits.argmax(-1) for s in states[1:]], 0).tolist(),
                                              dtype=np.int8))
                outputs.append(ranked.raw.measurement * ranked.raw.scale)
                outputs.extend(same_dose_readouts(y, ranked))
                if side == "wisig":
                    outputs.extend(s.anchor * s.raw.scale for s in states)
            if arms == SUPPORT_ARMS:
                for m, s in zip(models, states, strict=True):
                    q = y / s.raw.scale
                    observed, _, _, _, _, observed_mask = m.measurement(q, q - s.raw.measurement, fixed_support=True)
                    torch.testing.assert_close(s.support.sum(-1), observed_mask.sum(-1))
                    torch.testing.assert_close(power(blocks(q - s.measured)), power(blocks(q - observed)),
                                               atol=2e-6, rtol=2e-4)
                    outputs.append(observed * s.raw.scale)
            if arms in (SIMULATOR_ARMS, REPEATED_ARMS, PRECISION_ARMS):
                if arms == PRECISION_ARMS:
                    outputs.extend(s.raw.write.base.center * s.raw.scale for s in states)
                else:
                    outputs.extend(s.raw.write.center * s.raw.scale for s in states)
                outputs.extend(s.inverse * s.raw.scale for s in states)
            elif arms == BOUNDED_ARMS:
                outputs.extend(s.raw.write.base.center * s.raw.scale for s in states)
                for index in (0, 1):
                    outputs.extend(s.raw.write.alternatives[index] * s.raw.scale for s in states)
            elif arms == SHAPE_ARMS:
                outputs.extend(s.raw.write.base.center * s.raw.scale for s in states)
                phase = states[0]
                for index, magnitude in enumerate((.003, .012)):
                    outputs.append(phase.raw.write.fixed_output(phase.final, magnitude) * phase.raw.scale)
                    outputs.extend(s.raw.write.alternatives[index] * s.raw.scale for s in states[1:])
            elif arms == CLEAN_EFFECT_ARMS:
                outputs.extend(s.raw.write.base.center * s.raw.scale for s in states)
                for magnitude in (.003, .012):
                    outputs.extend(s.raw.write.fixed_output(s.final, magnitude) * s.raw.scale for s in states)
            elif arms == NATIVE_WRITE_ARMS:
                outputs.extend(s.raw.write.center * s.raw.scale for s in states)
                matched = [s.raw.write.matched_outputs() for s in states]
                for readouts in zip(*matched, strict=True):
                    outputs.extend(x * s.raw.scale for x, s in zip(readouts, states, strict=True))
            elif arms == REPLAY_ARMS:
                outputs.extend(s.raw.write.center * s.raw.scale for s in states)
                outputs.extend(s.raw.solver.first * s.raw.scale for s in states)
                outputs.extend(s.inverse * s.raw.scale for s in states)
            elif arms == PEER_ARMS:
                outputs.extend(s.raw.write.center * s.raw.scale for s in states)
                matched = [m.matched_measurements(y, s) for m, s in zip(models, states, strict=True)]
                for readout in zip(*matched, strict=True):
                    outputs.extend(v * s.raw.scale for v, s in zip(readout, states, strict=True))
            elif arms == STRUCTURE_ARMS:
                for field in ("advanced", "filled", "center"):
                    outputs.extend(getattr(s.raw.write, field) * s.raw.scale for s in states)
                phase = states[1]
                outputs.extend(y * phase.raw.scale for y in phase.raw.write.matched_outputs())
            elif arms == DOSE_ARMS:
                outputs.extend(s.raw.write.center * s.raw.scale for s in states)
                outputs.extend(s.raw.write.radial_only() * s.raw.scale for s in states)
                outputs.extend(s.unguarded * s.raw.scale for s in states)
            elif arms == TRACE_ARMS:
                outputs.extend(s.initial * s.raw.scale for s in states)
                outputs.extend(s.unguarded * s.raw.scale for s in states)
            elif arms in OVERLAP_FAMILIES:
                outputs.extend(s.first_measurement * s.raw.scale for s in states)
                outputs.extend(s.unguarded * s.raw.scale for s in states)
            if arms == OVERLAP_GAIN_ARMS:
                for s in states:
                    observed = y / s.raw.scale
                    no_gain = observed + s.activity * (s.guide - observed)
                    torch.testing.assert_close(power(s.first_measurement - no_gain),
                                               power(s.counterfactual - no_gain), atol=2e-7, rtol=2e-4)
                    outputs.append(s.counterfactual * s.raw.scale)
            if aperture_diagnostics(side, arms):
                outputs.extend(s.anchor * s.raw.scale for s in states)
                outputs.extend((s.final - s.tail_edit) * s.raw.scale for s in states)
            logits = [reader(v) for v in outputs]
            if any(t.shape != (len(y), identity.CLASSES_PER_SIDE[side]) or not bool(t.isfinite().all()) for t in logits):
                raise ValueError("Nonfinite same-side frozen prediction")
            rows.append(np.asarray(torch.stack([t.argmax(1) for t in logits]).tolist(), dtype=np.int16))
            den = power(clean).clamp_min(1e-8)
            level = power(y).clamp_min(1e-8).sqrt()
            metrics.append(np.asarray(torch.stack([torch.stack((
                (power(v - clean) / den)[:, 0], (power(v - y).sqrt() / level)[:, 0]))
                for v in outputs]).tolist()))
        scores.append(np.concatenate(rows, -1))
        wave.append(np.concatenate(metrics, -1))
        if branch_rows:
            choices.append(np.concatenate(branch_rows, 1))
        print("CONSISTENT_PREDICTED", side, panel, scene, len(ids), flush=True)
    diagnostics = {"basis_choices": np.stack(choices)} if choices else {}
    bench.save_npz(out / "predictions.npz", side=side, panel=panel, seed=seed, ids=ids, rx=rx, day=day,
                   views=bench.SCENES, modes=modes(arms, side), predictions=np.stack(scores), wave=np.stack(wave),
                   expanded_source=expanded_source,
                   **diagnostics)
    print("CONSISTENT_PREDICTIONS_FROZEN", side, panel, flush=True)


def score(project, side, root, seed, arms, *, expanded_source=False):
    from . import adaptive_iq_frontend_study as bench
    from . import conditioned_iq_recovery_identity as identity
    from . import packet_dose_ladder as ladder
    from .packet_iq_policy import BASELINES, pair_summary

    labels = modes(arms, side)
    data = []
    for k in (0, 1):
        folder = root / f"panel{k}"
        ids, rx, day = ladder.selection(folder, side, k)
        f = bench.load_npz(folder / "predictions.npz")
        p, w = f["predictions"], f["wave"]
        if (str(f["side"]) != side or int(f["seed"]) != seed or int(f["panel"]) != k
                or bool(f.get("expanded_source", False)) != expanded_source
                or tuple(f["views"]) != bench.SCENES or tuple(f["modes"]) != labels
                or p.shape != (7, len(labels), len(ids)) or p.min() < 0 or p.max() >= identity.CLASSES_PER_SIDE[side]
                or w.shape != (7, len(labels), 2, len(ids)) or not np.isfinite(w).all()
                or any(not np.array_equal(f[key], v) for key, v in zip(("ids", "rx", "day"), (ids, rx, day), strict=True))):
            raise ValueError("Prediction matrix not fully frozen")
        data.append((ids, rx, p, w))
    if np.intersect1d(data[0][0], data[1][0]).size:
        raise ValueError("Independent source panels overlap")
    hits = [p == identity.source_truth(project, side, ids, rx)[None, None] for ids, rx, p, _ in data]

    def summary(correct, wave, rx):
        baseline = correct[:, 0]
        return {mode: dict(practical=pair_summary(correct[1:, k], baseline[1:], np.ones_like(baseline[1:]), rx),
                           clean_net=int(correct[0, k].sum() - baseline[0].sum()),
                           correct=correct[:, k].sum(-1).tolist(),
                           scene_net=(correct[:, k].sum(-1) - baseline.sum(-1)).tolist(),
                           nmse=float(wave[1:, k, 0].mean()), edit_rms=float(wave[1:, k, 1].mean()))
                for k, mode in enumerate(labels)}

    panels = [summary(z, row[3], row[1]) for z, row in zip(hits, data, strict=True)]
    combined = summary(np.concatenate(hits, -1), np.concatenate([row[3] for row in data], -1),
                       np.concatenate([row[1] for row in data]))
    qualify = {arm: bool(all(z[arm]["practical"]["net"] > 0 and z[arm]["clean_net"] >= 0 for z in panels)
                         and combined[arm]["practical"]["ci95_pp"][0] > 0) for arm in arms}
    bench.write_json(root / "consistent_scores.json", dict(side=side, baseline=BASELINES[side],
                     seed=seed, scenes=bench.SCENES, panels=panels, combined=combined, qualify=qualify))
    print("CONSISTENT_TRUTH_LAST_COMPLETE", side, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "predict", "score", "smoke"))
    p.add_argument("side", choices=tuple(NATIVE))
    p.add_argument("project", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--arm", choices=ARMS + GAUGE_ARMS + HARD_ARMS + BASIS_ARMS + SUPPORT_ARMS
                   + OVERLAP_ARMS + OVERLAP_GAIN_ARMS + PHASE_ARMS)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--seed", type=int, default=MODEL_SEED)
    p.add_argument("--panel", type=int, choices=(0, 1))
    p.add_argument("--models", type=Path)
    family = p.add_mutually_exclusive_group()
    family.add_argument("--gauge", action="store_true")
    family.add_argument("--hard-aperture", action="store_true")
    family.add_argument("--basis", action="store_true")
    family.add_argument("--learned-support", action="store_true")
    family.add_argument("--overlap-innovation", action="store_true")
    family.add_argument("--overlap-gain", action="store_true")
    family.add_argument("--phase-transport", action="store_true")
    family.add_argument("--phase-trajectory", action="store_true")
    family.add_argument("--trace-coupled-action", action="store_true")
    family.add_argument("--trace-window-dose", action="store_true")
    family.add_argument("--structure-writeback", action="store_true")
    family.add_argument("--cross-window-observation", action="store_true")
    family.add_argument("--replay-guided-solver", action="store_true")
    family.add_argument("--receiver-transport", action="store_true")
    family.add_argument("--clean-effect", action="store_true")
    family.add_argument("--phase-shape", action="store_true")
    family.add_argument("--bounded-shape", action="store_true")
    family.add_argument("--simulator-supervised", action="store_true")
    family.add_argument("--independent-practical", action="store_true")
    family.add_argument("--spectral-solver-precision", action="store_true")
    p.add_argument("--geometry-covered", action="store_true")
    p.add_argument("--full-coverage", action="store_true")
    p.add_argument("--shared-geometry", action="store_true")
    p.add_argument("--expanded-source", action="store_true")
    a = p.parse_args()
    if a.spectral_solver_precision:
        arms = PRECISION_ARMS
    elif a.independent_practical:
        arms = REPEATED_ARMS
    elif a.simulator_supervised:
        arms = SIMULATOR_ARMS
    elif a.bounded_shape:
        arms = BOUNDED_ARMS
    elif a.phase_shape:
        arms = SHAPE_ARMS
    elif a.clean_effect:
        arms = CLEAN_EFFECT_ARMS
    elif a.receiver_transport:
        arms = NATIVE_WRITE_ARMS
    elif a.replay_guided_solver:
        arms = REPLAY_ARMS
    elif a.cross_window_observation:
        arms = PEER_ARMS
    elif a.structure_writeback:
        arms = STRUCTURE_ARMS
    elif a.trace_window_dose:
        arms = DOSE_ARMS
    elif a.trace_coupled_action:
        arms = TRACE_ARMS
    elif a.phase_trajectory:
        arms = TRAJECTORY_ARMS
    elif a.phase_transport:
        arms = TRANSPORT_ARMS
    elif a.overlap_gain:
        arms = OVERLAP_GAIN_ARMS
    elif a.overlap_innovation:
        arms = OVERLAP_ARMS
    elif a.learned_support:
        arms = SUPPORT_ARMS
    elif a.basis:
        arms = BASIS_ARMS
    else:
        arms = HARD_ARMS if a.hard_aperture else GAUGE_ARMS if a.gauge else ARMS
    if a.geometry_covered and (arms not in (HARD_ARMS, BASIS_ARMS, SUPPORT_ARMS) or a.side != "wisig"
                              or (a.stage == "fit" and a.arm not in arms)):
        p.error("Geometry coverage requires a WiSig supported basis or hard-aperture family")
    if a.shared_geometry and (arms not in (SUPPORT_ARMS, *OVERLAP_FAMILIES) or a.geometry_covered
                              or (a.stage == "fit" and a.arm not in arms)):
        p.error("Shared geometry requires learned support with same-side timing labels")
    if a.full_coverage and (arms not in (SUPPORT_ARMS, *OVERLAP_FAMILIES) or (a.side != "lora" and not a.shared_geometry)
                            or (a.stage == "fit" and a.arm not in arms)):
        p.error("Full source coverage requires learned support")
    if a.stage in ("fit", "predict") and (arms in OVERLAP_FAMILIES or any(a.arm in group for group in OVERLAP_FAMILIES)):
        if arms not in OVERLAP_FAMILIES or not (a.shared_geometry and a.full_coverage):
            p.error("Overlap family requires the same complete geometry sweep on both data sets")
    if a.expanded_source and (not a.shared_geometry or not a.full_coverage or any(arm not in SOLVER_ARMS for arm in arms)):
        p.error("Expanded source coverage requires exact same-side solver targets and a complete shared sweep")
    if arms == REPEATED_ARMS and not a.expanded_source:
        p.error("The independent practical pair contract requires the expanded source roles")
    if a.stage == "fit":
        fit(a.project, a.side, a.root, a.arm, a.seed, a.steps, a.batch,
            covered=a.geometry_covered, full_coverage=a.full_coverage, shared_geometry=a.shared_geometry,
            expanded_source=a.expanded_source)
    elif a.stage == "predict":
        predict(a.project, a.side, a.root, a.models, a.batch, a.panel, a.seed, arms,
                covered=a.geometry_covered, full_coverage=a.full_coverage, shared_geometry=a.shared_geometry,
                expanded_source=a.expanded_source)
    elif a.stage == "score":
        score(a.project, a.side, a.root, a.seed, arms, expanded_source=a.expanded_source)
    else:
        smoke(arms)


if __name__ == "__main__":
    main()
