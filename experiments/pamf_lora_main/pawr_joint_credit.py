"""Which observations and distinct packets did the two added corrections save?"""
import argparse
import json
from pathlib import Path

import torch


def count(mask):
    return dict(observations=int(mask.sum()), packets=int(mask.any(0).sum()),
                by_draw=mask.reshape(3, 2, -1).sum((1, 2)).tolist())


def credit(native, pawr, ref, common, d, g, both):
    # d and g include the identical common term at the original scale.
    saved = both & ~common
    harmed = ~both & common
    result = {}
    for label, mask in (("saved", saved), ("lost", harmed)):
        changes = (d != common, g != common)
        groups = {}
        for name, left, right in (("D", 1, 0), ("G", 0, 1), ("either", 1, 1), ("joint", 0, 0)):
            hit = mask & (changes[0] == left) & (changes[1] == right)
            groups[name] = dict(total=count(hit), both_failed=count(hit & ~native & ~pawr),
                                both_ok=count(hit & native & pawr), reference_ok=count(hit & ref),
                                native_ok=count(hit & native), pawr_ok=count(hit & pawr))
        assert sum(k["total"]["observations"] for k in groups.values()) == int(mask.sum())
        result[label] = dict(total=count(mask), groups=groups, both_failed=count(mask & ~native & ~pawr),
                             both_ok=count(mask & native & pawr), reference_ok=count(mask & ref),
                             native_ok=count(mask & native), pawr_ok=count(mask & pawr))
    result["D_G_packet_overlap"] = int(((saved & d & ~g).any(0) & (saved & ~d & g).any(0)).sum())
    result["gain_loss_packet_overlap"] = int((saved.any(0) & harmed.any(0)).sum())
    for label, other in (("D", g), ("G", d), ("native", native), ("pawr", pawr)):
        changes = both.int()-other.int()
        net = changes.sum(0)
        result[label] = dict(net=int(net.sum()), packets_up=int((net > 0).sum()),
                             packets_down=int((net < 0).sum()), gains=count(changes > 0), harms=count(changes < 0))
    return result


def analyze(folder, side):
    path = folder/side
    info = json.loads((path/"source-u.json").read_text(encoding="utf8"))
    name, draws, n = {2026122263: ("separate", [9, 10, 11], 6 if side == "wisig" else 2),
                      2026122323: ("expanded", [18, 19, 20], 1)}[info["seed"]]
    if info["side"] != side or info["hold"] != [450]*n or info["additional_draws"] != draws:
        raise ValueError("Different packet set or draws")
    groups = []
    keys = ("reference", "shared", "natural_g", "natural_d", "full")
    for i in range(n):
        b = torch.load(path/f"effects-{i}.pt", map_location="cpu", weights_only=True)
        if b["side"] != side or b["group"] != i or len(b["panels"]) != 13:
            raise ValueError("Different intervention group")
        j = list(b["methods"]).index(name)
        columns = [list(b["actions"]).index(k) for k in keys]
        controls = torch.stack([p[0] for p in b["panels"][1:]])[..., [0 if side == "wisig" else 1, 2]]
        actions = torch.stack([p[1][:, j, columns] for p in b["panels"][1:]])
        data = torch.cat((controls, actions), -1)
        if data.shape != (12, 450, 7) or data.dtype != torch.bool:
            raise ValueError("Missing paired Boolean observations")
        for scope, start in (("archive", 0), ("redraw", 6)):
            row = info["panels"][i]["results"][scope]
            expected = [row["controls"][k] for k in ("native", "pawr")]
            expected += [row["methods"][name]["variants"][k]["count"] for k in keys]
            if expected != data[start:start+6].sum((0, 1)).tolist():
                raise ValueError("One or more interventions differ from the original report")
        groups.append(data)
    table = torch.cat(groups, 1)
    return dict(side=side, run=folder.name, method=name, packets=n*450,
                archive=credit(*table[:6].unbind(-1)), redraw=credit(*table[6:].unbind(-1)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("side", choices=("wisig", "lora"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(analyze(args.folder, args.side)))
