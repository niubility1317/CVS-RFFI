"""Paired source outcomes for packet projection and segment signs. No model or IQ input."""
import argparse
from pathlib import Path
import json

import torch


PREVIOUS = (
    "20261213-phase1-pawr-orthogonal-shape-lora-wisig-s2026122253-r01",
    "20261213-phase1-pawr-signed-response-lora-wisig-s2026122263-r01",
    "20261213-phase1-pawr-output-reversal-lora-wisig-s2026122283-r03",
)
PROJECTED = "20261213-phase1-pawr-packet-projection-lora-wisig-s2026122293-r01"
CODED = "20261213-phase1-pawr-coded-segments-lora-wisig-s2026122303-r01"


def read(directory, side):
    folder = directory / side
    meta = json.loads((folder/"source-u.json").read_text(encoding="utf8"))
    obj = torch.load(folder/"effects-0.pt", weights_only=True, map_location="cpu")
    if (meta["side"] != side or obj["side"] != side or obj["group"] != 0 or len(obj["panels"]) != 13
            or list(obj["methods"]) != meta["methods"] or meta["archive_seed"] != 2026122103):
        raise ValueError("Expected group zero, original controls and recorded decision fields")
    fixed, outputs, role, eligible, support = [torch.stack([v[k] for v in obj["panels"]]) for k in range(5)]
    if outputs.shape != (13, 450, len(meta["methods"]), 18) or outputs.dtype != torch.bool:
        raise ValueError("Incomplete paired Boolean predictions")
    choices = dict(zip(obj["actions"], outputs.unbind(-1), strict=True))
    if not (choices["reference"] == choices["reference"][..., :1]).all():
        raise ValueError("Different reference choices in the same row")
    return meta, (fixed, role, eligible, support, choices["reference"][..., 0]), choices


def delta(actual, other):
    diff = actual.int()-other.int()
    return dict(gain=int((diff > 0).sum()), loss=int((diff < 0).sum()), delta=int(diff.sum()),
                repeats=diff.reshape(3, 2, 450).sum((1, 2)).tolist(),
                sectors=diff.reshape(3, 2, 450).sum((0, 2)).tolist())


def gains(full, alternatives, native, pawr, ref):
    """All four withdrawals must agree on the very same example."""
    rescued = full & ~alternatives.any(-1)
    damaged = ~full & alternatives.all(-1)
    return dict(all_four=int(rescued.sum()), lost_four=int(damaged.sum()),
                novel=int((rescued & ~native & ~pawr).sum()), new_to_ref=int((rescued & ~ref).sum()),
                ref_already=int((rescued & ref).sum()),
                damage_both=int((damaged & native & pawr).sum()),
                draw_gain=rescued.reshape(3, 2, 450).sum((1, 2)).tolist(),
                draw_loss=damaged.reshape(3, 2, 450).sum((1, 2)).tolist())


def audit(wave, native, pawr):
    full, ref = wave["full"], wave["reference"]
    result = dict(count=int(full.sum()), new_both=int((full & ~native & ~pawr).sum()),
                  harm_both=int((~full & native & pawr).sum()),
                  reference=delta(full, ref), shared=delta(full, wave["shared"]),
                  synergy=int((full & ~wave["shared"] & ~wave["natural_d"] & ~wave["natural_g"]).sum()))
    for label, peer in (("d", "g"), ("g", "d")):
        removed = [wave[f"{k}_{label}"] for k in ("natural", "matched", "refit")]
        removed.append(wave[f"endpoint_{peer}"])
        credit = gains(full, torch.stack(removed, -1), native, pawr, ref)
        credit["natural"] = delta(full, removed[0])
        credit["natural_saved_before"] = int((full & ~removed[0] & ref).sum())
        credit["natural_novel"] = int((full & ~removed[0] & ~native & ~pawr).sum())
        credit["matched_vs_refit"] = int((removed[1] != removed[2]).sum())
        result[label] = credit
    return result


def summary(runs, side, include_codes):
    selected = [*PREVIOUS, PROJECTED]+([CODED] if include_codes else [])
    records = [read(runs/key, side) for key in selected]
    ref = records[3][1]
    if records[3][0]["additional_draws"] != [15, 16, 17]:
        raise ValueError("Unregistered disturbance block")
    for i, (meta, controls, _) in enumerate(records):
        stop = 7 if i < 3 else 13
        if any(not torch.equal(t[:stop], u[:stop]) for t, u in zip(ref, controls, strict=True)):
            raise ValueError("Controls, selected reference or support masks are not paired")
        if i >= 3 and meta["additional_draws"] != [15, 16, 17]:
            raise ValueError("Different redraw settings")
    if include_codes and records[4][0]["parent"] != PROJECTED:
        raise ValueError("Unmatched projected waveform parent")
    out = dict(side=side, inputs=selected, panels={})
    for scope, rows in (("archive", slice(1, 7)), ("redraw", slice(7, 13))):
        fixed = ref[0][rows]
        native = fixed[..., 0 if side == "wisig" else 1]
        pawr = fixed[..., 2]
        before = native | pawr
        all_wave, table = [], {}
        for i, (meta, _, waves) in enumerate(records):
            if i < 3 and scope == "redraw":
                continue
            all_wave.append(waves["full"][rows])
            for j, mode in enumerate(meta["methods"]):
                v = f"V{1+3*i+j}"
                info = meta["panels"][0]["results"][scope]["methods"][mode]
                current = {k: z[rows, :, j] for k, z in waves.items()}
                item = audit(current, native, pawr)
                if item["count"] != info["variants"]["full"]["count"] or item["new_both"] != info["new"]:
                    raise ValueError("Mismatch with archived retention and novel credit")
                if i >= 3:
                    item["versus_V12"] = delta(current["full"], records[3][2]["full"][rows, :, 2])
                    if i == 4:
                        item["versus_V13"] = delta(current["full"], records[4][2]["full"][rows, :, 0])
                    if scope == "archive":
                        for k, prev, pos in (("V4", 1, 0), ("V8", 2, 1)):
                            item["versus_"+k] = delta(current["full"], records[prev][2]["full"][rows, :, pos])
                table[v] = item
        unions = {}
        bank = torch.zeros_like(native)
        for i, waves in enumerate(all_wave):
            family = i if scope == "archive" else i+3
            cover = waves.any(-1)
            key = f"V{3*family+1}-V{3*family+3}"
            unions[key] = dict(group=int(cover.sum()), previous=int(bank.sum()),
                               adds=int((cover & ~bank).sum()), missed=int((~cover & bank).sum()),
                               novel=int((cover & ~bank & ~before).sum()), best=int(waves.sum((0, 1)).max()))
            bank |= cover
        out["panels"][scope] = dict(models=table, unions=unions, reachable=int(bank.sum()),
                                   native=int(native.sum()), pawr=int(pawr.sum()), both_miss=int((~before).sum()))
    return out


def migration(full, before, reference):
    """Partition paired changes by the state before any correction."""
    return dict(repaired=int((full & ~before & reference).sum()),
                newly_rescued=int((full & ~before & ~reference).sum()),
                newly_harmed=int((~full & before & reference).sum()),
                lost_rescue=int((~full & before & ~reference).sum()))


def envelope(bend, gates, ref, native, pawr):
    """Partition realized new rescues and new damage without choosing on these flags."""
    if not torch.equal(bend[..., 0], gates[..., 0]):
        raise ValueError("Different V17 anchors")
    parent = bend[..., 0]
    matrix = torch.cat((bend[..., 1:], gates[..., 1:]), -1)
    results = {}
    for name, need, outcome in (("gained", ~parent, matrix), ("lost", parent, ~matrix)):
        valid = outcome & need[..., None]
        subset = valid.sum(-1)
        b, g = valid[..., :3].any(-1), valid[..., 3:].any(-1)
        changed = subset > 0
        both = (~native & ~pawr) if name == "gained" else (native & pawr)
        results[name] = dict(affected=int(changed.sum()), packets=int(changed.any(0).sum()),
                             reference_retained=int((changed & ref).sum()), both_baselines=int((changed & both).sum()),
                             wave_only=int((b & ~g).sum()), decision_only=int((g & ~b).sum()),
                             overlap=int((b & g).sum()), all_six=int((subset == 6).sum()),
                             sole_method=(valid & (subset == 1)[..., None]).sum((0, 1)).tolist())
    results["parent_harm"] = int((~parent & ref).sum())
    results["unresolved_harm"] = int((~parent & ref & ~matrix.any(-1)).sum())
    results["new_room"] = int((~parent & ~ref & matrix.any(-1)).sum())
    results["kept_by_parent"] = int(parent.sum())
    results["any_of_seven"] = int((parent | matrix.any(-1)).sum())
    results["all_seven"] = int((parent & matrix.all(-1)).sum())
    return results


def private_directions(directory, side):
    """Compare direction expansion and dose changes on the same observations."""
    meta, inputs, waves = read(directory, side)
    v17 = "20261213-phase1-pawr-private-directions-lora-wisig-s2026122323-r01"
    seed = meta["seed"]
    methods = {2026122323: ["single", "expanded", "marginal"],
               2026122333: ["expanded", "individual", "protected", "paired"],
               2026122343: ["expanded", "independent", "factorial", "guarded"]}[seed]
    followup = seed != 2026122323
    if (meta["methods"] != methods or meta["parent"] != (v17 if followup else PROJECTED)
            or meta["additional_draws"] != ([21, 22, 23] if followup else [18, 19, 20])):
        raise ValueError("Unexpected private-direction study")
    result = dict(side=side, run=directory.name, panels={})
    bend = None
    if followup:
        _, initial, baseline = read(directory.parent/v17, side)
        if any(not torch.equal(x[:7], y[:7]) for x, y in zip(initial, inputs, strict=True)):
            raise ValueError("V17 archived controls or action support changed")
        if any(not torch.equal(old[:7, :, 1], waves[k][:7, :, 0]) for k, old in baseline.items()):
            raise ValueError("Archived V17 wave interventions changed")
        if seed == 2026122343:
            peer = directory.parent/"20261213-phase1-pawr-branch-bending-lora-wisig-s2026122333-r02"/side/"effects-0.pt"
            if peer.exists():
                _, aligned, bend = read(peer.parent.parent, side)
                if any(not torch.equal(x, y) for x, y in zip(aligned, inputs, strict=True)):
                    raise ValueError("Nonmatching control observations")
                if any(not torch.equal(t[:, :, 0], waves[k][:, :, 0]) for k, t in bend.items()):
                    raise ValueError("Different V17 replay")
                result["aligned"] = peer.parent.parent.name
    for scope, rows in (("archive", slice(1, 7)), ("redraw", slice(7, 13))):
        fixed = inputs[0][rows]
        native, pawr = fixed[..., 0 if side == "wisig" else 1], fixed[..., 2]
        result["panels"][scope] = table = {}
        if bend is not None:
            result.setdefault("envelope", {})[scope] = envelope(
                bend["full"][rows], waves["full"][rows], waves["reference"][rows, :, 0], native, pawr)
        for j, mode in enumerate(meta["methods"]):
            wave = {k: x[rows, :, j] for k, x in waves.items()}
            table[mode] = item = audit(wave, native, pawr)
            full, shared = wave["full"], wave["shared"]
            if not torch.equal(shared, wave["reference"]):
                raise ValueError("Expected a zero shared waveform")
            only_d, only_g = wave["natural_g"], wave["natural_d"]
            gain = full & ~shared
            item["rescues"] = [int((gain & (only_d == d) & (only_g == g)).sum())
                               for d, g in ((1, 0), (0, 1), (1, 1), (0, 0))]
            item["joint_harm"] = int((~full & shared & only_d & only_g).sum())
            item["new_vs_both"] = [int((gain & ~native & ~pawr & (only_d == d) & (only_g == g)).sum())
                                   for d, g in ((1, 0), (0, 1), (1, 1), (0, 0))]
            if j:
                item["previous"] = delta(full, waves["full"][rows, :, j-1])
            if followup:
                item["versus_v17"] = {}
                for key in ("full", "natural_g", "natural_d", "matched_g", "matched_d", "refit_g", "refit_d"):
                    old = waves[key][rows, :, 0]
                    item["versus_v17"][key] = dict(**delta(wave[key], old),
                                                   **migration(wave[key], old, shared))
                item["harms"] = [int((~full & shared & (only_d == d) & (only_g == g)).sum())
                                 for d, g in ((0, 1), (1, 0), (0, 0), (1, 1))]
                if sum(item["harms"]) != item["shared"]["loss"]:
                    raise ValueError("Damage partition not exhaustive")
            stored = meta["panels"][0]["results"][scope]["methods"][mode]
            if (item["count"] != stored["variants"]["full"]["count"] or item["new_both"] != stored["new"]
                    or sum(item["rescues"]) != item["shared"]["gain"]):
                raise ValueError("Incorrect count or inconsistent matched observations")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("side", choices=("wisig", "lora"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--coded", action="store_true")
    mode.add_argument("--private", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(private_directions(args.runs, args.side) if args.private else
                     summary(args.runs, args.side, args.coded)))
