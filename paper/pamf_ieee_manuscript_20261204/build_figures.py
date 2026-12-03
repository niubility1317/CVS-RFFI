from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.linewidth": 0.6, "savefig.bbox": "tight"})

scenes = ["clean", "practical_high", "practical_mid", "practical_low_suburban",
          "practical_high_urban", "practical_mid_urban", "practical_low_urban"]
names = ["Clean", "Suburban H", "Suburban M", "Suburban L",
         "Urban H", "Urban M", "Urban L"]
df = pd.read_csv(ROOT / "data/scene_summary.csv")
fig, ax = plt.subplots(figsize=(3.45, 2.85), layout="constrained")
y = np.arange(len(scenes))
for route, marker, offset, color, label in [("raw", "o", -.13, "#202020", "Direct"),
                                             ("DURA-LU", "s", .13, "#525c62", "DURA + PAMF")]:
    x = df[df.readout == route].set_index("scene").loc[scenes]
    ax.errorbar(x.accuracy_mean_pct, y + offset, xerr=x.accuracy_sd_pp,
                fmt=marker, color=color, markerfacecolor=("white" if route == "raw" else color),
                markersize=4, capsize=2, linewidth=.8, label=label)
ax.set(yticks=y, yticklabels=names, xlabel="Accuracy (%)", xlim=(45, 95))
ax.invert_yaxis()
ax.grid(axis="x", color="0.88", linewidth=.5)
ax.legend(loc="upper left", frameon=False, fontsize=7)
fig.savefig(OUT / "seven_scenes.pdf")
fig.savefig(OUT / "seven_scenes.png", dpi=220)
plt.close(fig)

df = pd.read_csv(ROOT / "data/branch_scenes.csv")
scenes = scenes[1:]
styles = [("w/o PA branch", "o", "-"), ("w/o Reference response", "s", "--"),
          ("w/o SIG-TIME", "^", ":")]
labels = ["Remove PA", "Remove reference", "Remove SIG-TIME"]
fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.45), sharex=True, sharey=True,
                         layout="constrained")
for ax, regime in zip(axes, ["CE", "SSL"]):
    base_panel = "Structure CE" if regime == "CE" else "Current factorial"
    base = df[(df.panel == base_panel) & (df.variant == "Full three-view")].set_index("scene")
    panel = "Structure CE" if regime == "CE" else "Structure SSL"
    for (variant, marker, linestyle), label in zip(styles, labels):
        row = df[(df.panel == panel) & (df.variant == variant)].set_index("scene")
        delta = row.loc[scenes, "accuracy_mean_pct"].to_numpy() - base.loc[scenes, "accuracy_mean_pct"].to_numpy()
        ax.plot(np.arange(6), delta, marker=marker, linestyle=linestyle, color="0.18",
                markerfacecolor="white", markersize=3.4, linewidth=.9, label=label)
    ax.axhline(0, color="0.45", linewidth=.6)
    ax.grid(axis="y", color="0.88", linewidth=.5)
    ax.set_ylabel(regime + " change (pp)")
axes[-1].set_xticks(np.arange(6), ["S-H", "S-M", "S-L", "U-H", "U-M", "U-L"])
axes[0].legend(loc="center", bbox_to_anchor=(.51, .55), fontsize=6.5, frameon=False)
fig.savefig(OUT / "branch_scene_effects.pdf")
fig.savefig(OUT / "branch_scene_effects.png", dpi=220)
plt.close(fig)
print("Wrote figures/seven_scenes.pdf and figures/branch_scene_effects.pdf")
