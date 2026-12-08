"""Check the manuscript's displayed two-decimal results against saved summaries."""
from pathlib import Path
import re
import pandas as pd

root = Path(__file__).resolve().parent
data = root / "data"
checks = []


def close(label, actual, displayed, tolerance=0.0051):
    actual = float(actual)
    if abs(actual - displayed) > tolerance:
        raise AssertionError(f"{label}: {actual} differs from displayed {displayed}")
    checks.append(label)


def one(df):
    if len(df) != 1:
        raise AssertionError(f"Expected one source row, found {len(df)}")
    return df.iloc[0]


summary = pd.read_csv(data / "star_b_all_summary.csv")
main = summary[(summary.setting == "F0") & (summary.population == "cross_rx") &
               (summary.route == "raw")]
expected = {
    "RIEI": (61.63, 1.89, 49.95, 1.55, 44.58, 2.77),
    "DRIFT": (66.12, 3.20, 56.76, 2.29, 55.97, 1.28),
    "IB-RFF": (66.63, 2.29, 52.57, 2.17, 50.55, 2.07),
    "SDG": (74.32, 1.52, 65.30, 1.14, 65.11, 0.85),
    "Receiver-Agnostic RFFI": (69.19, 3.55, 55.63, 2.30, 55.47, 1.19),
    "STAR-RFFI B": (76.17, 2.56, 68.14, 2.27, 68.42, 2.13),
    "PAMF": (88.29, 1.06, 71.16, 0.41, 70.97, 0.41),
}
for method, values in expected.items():
    clean = one(main[(main.method == method) & (main["view"] == "clean")])
    six = one(main[(main.method == method) & (main["view"] == "six_practical_mean")])
    assert int(clean["n"]) == int(six["n"]) == 3
    for suffix, actual, displayed in zip(
        ("clean mean", "clean SD", "six mean", "six SD", "six F1", "six F1 SD"),
        (clean.accuracy_mean, clean.accuracy_sd, six.accuracy_mean, six.accuracy_sd,
         six.macro_f1_mean, six.macro_f1_sd), values
    ):
        close(method + " " + suffix, actual, displayed)

per_seed = pd.read_csv(data / "star_b_per_seed.csv")
q = per_seed[(per_seed.setting == "F0") & (per_seed.population == "cross_rx") &
             (per_seed.route == "raw") & (per_seed["view"] == "six_practical_mean")]
assert len(q) == 3 and q.seed.nunique() == 3
close("STAR B mean from individual seeds", q.b_accuracy.mean(), 68.14)
close("STAR B SD from individual seeds", q.b_accuracy.std(ddof=1), 2.27)

branches = pd.read_csv(data / "branch_summary.csv")
expected_branch = {
    ("Structure CE", "Full three-view"): (83.69, 71.40),
    ("Structure CE", "w/o PA branch"): (78.74, 64.19),
    ("Structure CE", "w/o Reference response"): (82.49, 70.82),
    ("Structure CE", "w/o SIG-TIME"): (83.36, 70.52),
    ("Structure CE", "w/o Time coordinate"): (83.60, 70.84),
    ("Current factorial", "Full three-view"): (88.29, 71.16),
    ("Structure SSL", "w/o PA branch"): (83.97, 64.39),
    ("Structure SSL", "w/o Reference response"): (86.79, 70.94),
    ("Structure SSL", "w/o SIG-TIME"): (82.06, 67.32),
    ("Structure SSL", "w/o Time coordinate"): (87.56, 71.62),
}
for (panel, variant), (clean, six) in expected_branch.items():
    for scene, displayed in (("clean", clean), ("six_practical_mean", six)):
        row = one(branches[(branches.panel == panel) & (branches.variant == variant) &
                           (branches.scene == scene)])
        assert int(row.seed_n) == 3
        close(panel + " " + variant + " " + scene, row.accuracy_mean_pct, displayed)

scene = pd.read_csv(data / "scene_summary.csv")
for route, name, value in (
    ("raw", "clean", 88.29), ("DURA-LU", "clean", 88.33),
    ("raw", "practical_low_urban", 51.99),
    ("DURA-LU", "practical_low_urban", 68.57)
):
    row = one(scene[(scene.readout == route) & (scene.scene == name)])
    assert int(row.n_packets_per_scene) == 126000 and int(row.seed_n) == 3
    close(route + " " + name, row.accuracy_mean_pct, value)

stress = pd.read_csv(data / "dura_stress_overall.csv")
for panel, route, value in (
    ("cfo15k_mid_urban", "raw", 45.08), ("cfo15k_mid_urban", "dura", 45.41),
    ("rayleigh_tdl", "raw", 37.30), ("rayleigh_tdl", "dura", 26.17)
):
    row = one(stress[(stress.task == "cross_rx") & (stress.panel == panel) &
                     (stress.route == route)])
    assert int(row["count"]) == 3072
    close("stress " + panel + " " + route, 100 * row.accuracy, value)

label01 = summary[(summary.setting == "label01") & (summary.population == "cross_rx") &
                  (summary.route == "raw") & (summary.method == "PAMF")]
clean = one(label01[label01["view"] == "clean"])
six = one(label01[label01["view"] == "six_practical_mean"])
assert int(clean.n) == int(six.n) == 3
close("1% E50 setting clean", clean.accuracy_mean, 83.15)
close("1% E50 setting six mean", six.accuracy_mean, 69.86)
close("1% E50 setting six SD", six.accuracy_sd, 0.75)

columns = pd.read_csv(data / "star_b_method_columns.csv")
paired = columns[(columns.setting == "F0") & (columns.population == "cross_rx")]
def result(route, view, method):
    return float(one(paired[(paired.route == route) & (paired.view == view)])[method])

close("clean Main advantage", result("raw", "clean", "PAMF") - result("raw", "clean", "STAR-RFFI B"), 12.12)
close("six-condition Main advantage", result("raw", "six_practical_mean", "PAMF") - result("raw", "six_practical_mean", "STAR-RFFI B"), 3.02)
close("STAR B low urban direct", result("raw", "practical_low_urban", "STAR-RFFI B"), 60.64)
for method, raw, restored in (("Receiver-Agnostic RFFI", 55.63, 67.58),
                              ("STAR-RFFI B", 68.14, 67.96)):
    close(method + " direct six", result("raw", "six_practical_mean", method), raw)
    close(method + " restored six", result("DURA-LU", "six_practical_mean", method), restored)
source = summary[(summary.population == "cross_rx") & (summary.route == "raw") &
                 (summary["view"] == "six_practical_mean")]
def source_result(setting, method):
    row = one(source[(source.setting == setting) & (source.method == method)])
    assert int(row.n) == 3 and int(row["count"]) == 108000
    return float(row.accuracy_mean)

for setting, method, expected in (("m1-natural", "PAMF", 46.18),
                                  ("m3-natural", "PAMF", 70.42),
                                  ("m4-natural", "PAMF", 69.67),
                                  ("m4-natural", "STAR-RFFI B", 67.14)):
    close(setting + " " + method, source_result(setting, method), expected)
restore = pd.read_csv(data / "phase1_restoration_setting.csv")
for n, setting, expected in ((5, "m5-natural (common receivers)", 7.60),
                             (6, "m6-natural", 3.03)):
    restored = one(restore[restore.data_setting == f"{n} source receivers"])
    close(f"{n}-source restoration gain", restored.accuracy_mean_pct - source_result(setting, "PAMF"), expected)

classes = pd.read_csv(data / "low_urban_per_class.csv")
for route, expected in (("raw", 53.93), ("DURA-LU", 94.82)):
    observations = classes[(classes.transmitter == "6-15") & (classes.readout == route)]
    assert len(observations) == 3 and observations.model_seed.nunique() == 3
    close("6-15 recall " + route, observations.recall_pct.mean(), expected)

# Table I: low-elevation blocked probability averaged over uniform 10--30 degrees.
tex = (root / 'main.tex').read_text(encoding='utf-8')
channel_table = tex.split(r'\label{tab:channel}', 1)[1].split(r'\end{tabular}', 1)[0]
for environment, k, c in (('Suburban', 16600, 0.8), ('Urban', 7000, 0.2)):
    match = re.search(environment + r' \([SU]\) & ([\d,]+) & ([\d.]+) & ([\d.]+)\\%', channel_table)
    assert match and int(match.group(1).replace(',', '')) == k and float(match.group(2)) == c
    average_squared = (80**3 - 60**3) / (3 * 20)
    close(environment + ' low blocked probability', 100 * (1 - c) * average_squared / k,
          float(match.group(3)))

factorial = pd.read_csv(data / 'phase1_factorial.csv')
sup = factorial[(factorial.method == 'PAMF-Sup') & (factorial.scene == 'six_practical_mean')]
gain = float(one(sup[sup.channel_augmentation == True]).accuracy_mean_pct) - float(one(sup[sup.channel_augmentation == False]).accuracy_mean_pct)
close('supervised PAMF augmentation gain before rounding', gain, 27.80)

print(f"PASS: {len(checks)} numerical checks, source row counts, and seed counts")
