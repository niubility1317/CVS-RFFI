"""Build one side's offline comparison from published, aggregated scores only."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[2]
VIEWS = ("six", "clean", "practical_high", "practical_mid", "practical_low_suburban",
         "practical_high_urban", "practical_mid_urban", "practical_low_urban")
READERS = ("2026092701", "2026092702", "2026092703")
BATCHES = (
    (28, "teacher", "大教师与身份约束"),
    (28, "guard", "参考系与干净直通"),
    (28, "response", "重放与微扰差分"),
    (28, "inherit", "继承 PAGR 与实增益"),
    (29, "choice", "单包动作选择"),
    (29, "modal", "模态残差与条件交换"),
    (29, "carrier", "载波斜率与指纹保护"),
    (29, "consensus", "局部响应与共识"),
    (29, "periodic", "周期残差"),
    (30, "rxout", "周期场留一接收机"),
    (30, "stack", "折外正确性估计"),
    (30, "rank", "指纹排序"),
    (30, "committee", "十二个选择器共识"),
)
SIZES = {"wisig": {"cross_rx": 126000, "cross_both": 42000}, "lora": {"cross_rx": 30000}}


def run_id(day, key, side):
    if key == "teacher":
        return "20261228-phase1-pagr-teacher-wisig-lora-m28-r02"
    tail = {"rxout": "m10-r02" if side == "wisig" else "m10-r03", "inherit": "m6-r02"}
    return f"202612{day}-phase1-pagr-{key}-{side}-{tail.get(key, 'm6-r01')}"


def table(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(actual, expected, label):
    if not math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=1e-7):
        raise ValueError(f"{label} mismatch: {actual} vs {expected}")


def reported_selection(text, key):
    if key not in {"periodic", "rxout", "stack", "rank", "committee"}:
        return None
    pick = re.search(r"(?:源端选择|源规则保留) \*\*([A-Z]+)\*\*", text)
    if not pick:
        raise ValueError("Source decision missing for " + key)
    return pick[1]


def verify_scores(row, records, n, view):
    scenes = VIEWS[2:] if view == "six" else (view,)
    case = [(v, seed) for v in scenes for seed in READERS]
    subset = [records[pair] for pair in case]
    check(row["n_per_scene"], n, "population")
    check(sum(int(t["n"]) for t in subset), n * len(case), "reader judgments")
    for name in ("raw", "reference", "acc", "macro_f1"):
        check(row[name], mean(float(t[name]) for t in subset), name)
    by_reader = [mean(float(records[v, seed]["acc"]) for v in scenes) for seed in READERS]
    check(row["reader_sd"], stdev(by_reader), "reader SD")
    for name in ("fix", "harm", "lost_reference_fixes"):
        check(row[name], sum(int(t[name]) for t in subset), name)
    check(float(row["acc"]) - float(row["raw"]),
          100 * (int(row["fix"]) - int(row["harm"])) / (n * len(case)), "raw net")
    return by_reader


def population(arm, pop, n, metrics, pairs, changes, transfer, baseline):
    rows = [r for r in metrics if (r["arm"], r["pop"]) == (arm, pop)]
    match = [r for r in pairs if (r["arm"], r["pop"]) == (arm, pop)]
    records = {(r["view"], r["seed"]): r for r in match}
    if len(records) != 21 or len(match) != 21 or len(rows) != 8 or {r["view"] for r in rows} != set(VIEWS):
        raise ValueError(f"Incomplete matrix for {arm} / {pop}")
    output = {}
    for r in rows:
        v = r["view"]
        reader = verify_scores(r, records, n, v)
        for field in ("raw", "reference"):
            check(r[field], baseline.setdefault((pop, v, field), float(r[field])), "stable " + field)
        data = {k: float(r[k]) for k in ("acc", "raw", "reference", "macro_f1", "reader_sd",
                "weak_tx_acc", "weak_rx_acc", "matched") if r.get(k)}
        data.update({k: int(r[k]) for k in ("fix", "harm", "lost_reference_fixes")})
        data.update(weak_tx=r["weak_tx"], weak_rx=r["weak_rx"], reader=reader)
        if (arm, pop, v, "guide") in transfer:
            for group in ("guide", "held"):
                data[group] = float(transfer[arm, pop, v, group]["gain_pp"])
            check((data["guide"] + 2 * data["held"]) / 3,
                  data["acc"] - data["matched"], "guide and held readers")
        if v == "six" and (arm, pop) in changes:
            e = changes[arm, pop]
            check(e["judgments"], n * 18, "six-view total")
            check(e["net_vs_parent"], round((data["acc"] - data["reference"]) * n * 18 / 100), "parent net")
            check(e["lost_parent_fixes"], data["lost_reference_fixes"], "lost fixes")
            data["paired"] = {k: float(e[k]) for k in (
                "rescued_both_wrong", "recovered_raw", "lost_parent_fixes", "damaged_both_correct",
                "parent_fix_retention_pct", "net_vs_parent", "rx_improved", "rx_total",
                "rx_interval_low_pp", "rx_interval_high_pp")}
        output[v] = data
    return output


def batch(root, side, day, key, title, baseline):
    run = run_id(day, key, side)
    base = root / "automation_reports" / "CV-SincNet" / run
    folder = base / side
    page = (folder / "index.html").read_text(encoding="utf-8-sig")
    names = json.loads(re.search(r"names=(\{[^\n]*?\});", page)[1])
    chosen = reported_selection((base / "report.md").read_text(encoding="utf-8-sig"), key)
    metrics = table(folder, "metrics")
    pairs = table(folder, "paired")
    costs = table(folder, "cost")
    changes, transfer = {}, {}
    if (folder / "parent_changes.csv").exists():
        changes = {(r["arm"], r["pop"]): r for r in table(folder, "parent_changes")}
    if (folder / "reader_transfer.csv").exists():
        transfer = {(r["arm"], r["pop"], r["view"], r["reader_group"]): r
                    for r in table(folder, "reader_transfer")}
    source = table(folder, "source") if chosen else []
    expected = {"teacher": 14, "rxout": 10}.get(key, 6)
    if len(costs) != expected or set(names) != {r["arm"] for r in costs} or len(names) != expected:
        raise ValueError("Compared arms differ for " + run)
    if chosen and chosen != "PARENT" and chosen not in names:
        raise ValueError("Unknown source selection for " + run)
    entries = []
    for c in costs:
        arm = c["arm"]
        row = dict(arm=arm, label=names[arm], params=int(c["parameters"]),
                   ms=float(c["b1_median_ms"]), p95=float(c["b1_p95_ms"]))
        for pop, n in SIZES[side].items():
            row[pop] = population(arm, pop, n, metrics, pairs, changes, transfer, baseline)
        if source:
            sv = [r for r in source if r["arm"] == arm and r["view"] != "clean"]
            if len(sv) != 6 or set(r["view"] for r in sv) != set(VIEWS[2:]):
                raise ValueError("Incomplete source V")
            denom = sum(int(r["n"]) for r in sv)
            check(denom, 6480 if side == "wisig" else 3600, "source V")
            row["source"] = 100 * sum(int(r["parent_fix"]) - int(r["parent_harm"]) for r in sv) / denom
        entries.append(row)
    return dict(run=run, key=key, title=title, chosen=chosen, rows=entries)


def source_grid(root, side, stages):
    path = root / "docs"
    rows = table(path, f"PAGR_RECOVERY_{side.upper()}_SOURCE_20261230")
    receivers = [k for k in rows[0] if k.startswith("rx_")]
    if len(receivers) != 5 or len(rows) != 18 * 2 * 7 or any(r["side"] != side for r in rows):
        raise ValueError("Incorrect source grid")
    for batch_data in stages[-3:]:
        for item in batch_data["rows"]:
            subset = [r for r in rows if r["batch"] == batch_data["key"] and r["arm"] == item["arm"]]
            item["grid"] = {}
            for field in ("full", "held"):
                series = {}
                for v in VIEWS[1:]:
                    r, = (r for r in subset if r["field"] == field and r["view"] == v)
                    values = [int(r[k]) for k in ("n", "parent_fix", "parent_harm", *receivers)]
                    check(sum(values[3:]), values[1] - values[2], "fold net")
                    series[v] = values
                series["six"] = [sum(col) for col in zip(*(series[v] for v in VIEWS[2:]))]
                item["grid"][field] = series
            n, fix, harm, *_ = item["grid"]["full"]["six"]
            check(100 * (fix - harm) / n, item["source"], "source V deployment")
    return [key.replace("rx_", "") for key in receivers]


def build(side, root, output):
    baseline = {}
    stages = [batch(root, side, *stage, baseline) for stage in BATCHES]
    count = sum(len(b["rows"]) for b in stages)
    check(count, 90, "comparison rows")
    radios = source_grid(root, side, stages)
    payload = json.dumps({"side": side, "radios": radios, "sizes": SIZES[side], "stages": stages},
                         ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", r"<\/")
    title = {"wisig": "WiSig Main", "lora": "LoRa Full"}[side]
    template = Path(__file__).with_name("progress_template.html").read_text(encoding="utf-8")
    dest = output / f"PAGR_RECOVERY_{side.upper()}_20261230.html"
    dest.write_text(template.replace("%%TITLE%%", title).replace("%%PAYLOAD%%", payload),
                    encoding="utf-8", newline="\n")
    print(f"{side}  {count} versions  {len(stages)} batches  {count * 21 * len(SIZES[side])} paired rows  {dest}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("side", choices=SIZES)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--output", type=Path, default=ROOT / "docs")
    args = cli.parse_args()
    build(args.side, args.root, args.output)
