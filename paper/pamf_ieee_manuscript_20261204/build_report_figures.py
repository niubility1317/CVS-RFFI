"""Redraw selected report comparisons from the packaged verified summaries."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'figures'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                     'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.bbox': 'tight'})

methods = [
    ('RIEI', 'RIEI + PL', '#777777', 'v', ':'),
    ('DRIFT', 'DRIFT + PL', '#b07aa1', 'P', ':'),
    ('IB-RFF', 'IB-RFF + PL', '#9c755f', 'X', ':'),
    ('SDG', 'SDG + PL', '#59a14f', '^', '--'),
    ('Receiver-Agnostic RFFI', 'Receiver-agnostic', '#76b7b2', 'D', '--'),
    ('STAR-RFFI', 'STAR-RFFI', '#f28e2b', 's', '--'),
    ('STAR-RFFI B', 'STAR-RFFI B', '#e15759', 'o', '--'),
    ('PAMF', 'PAMF', '#245aa8', 'o', '-'),
]
scenes = ['clean', 'practical_high', 'practical_mid', 'practical_low_suburban',
          'practical_high_urban', 'practical_mid_urban', 'practical_low_urban']
summary = pd.read_csv(ROOT / 'data/star_b_method_columns.csv')
main = summary[(summary.setting == 'F0') & (summary.population == 'cross_rx')]

def values(route, views, name):
    subset = main[main.route == route].set_index('view')
    assert subset.index.is_unique and all(v in subset.index for v in views)
    result = subset.loc[views, name].to_numpy(dtype=float)
    assert np.isfinite(result).all()
    return result

fig, ax = plt.subplots(figsize=(7.0, 3.4), layout='constrained')
for key, name, color, marker, style in methods:
    ax.plot(range(7), values('raw', scenes, key), label=name, color=color,
            marker=marker, linestyle=style, linewidth=2 if key == 'PAMF' else 1.05,
            markersize=4 if key == 'PAMF' else 3.2)
ax.plot(range(7), values('DURA-LU', scenes, 'PAMF'), label='PAMF + DURA-LU',
        color='#245aa8', marker='s', linestyle='-', linewidth=2, markersize=4)
ax.set_xticks(range(7), ['Clean', 'S-H', 'S-M', 'S-L', 'U-H', 'U-M', 'U-L'])
ax.set_ylabel('Accuracy (%)')
ax.set_ylim(25, 100)
ax.grid(axis='y', color='#dddddd', linewidth=.55)
ax.set_axisbelow(True)
ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(.5, 1.33), frameon=False,
          columnspacing=1.0, handlelength=2.1, fontsize=7)
fig.savefig(OUT / 'report_conditions.pdf')
plt.close(fig)

fig, ax = plt.subplots(figsize=(3.45, 3.05), layout='constrained')
for i, (key, name, _, _, _) in enumerate(methods):
    raw = values('raw', ['six_practical_mean'], key)[0]
    restored = values('DURA-LU', ['six_practical_mean'], key)[0]
    ax.plot([raw, restored], [i, i], color='#9a9a9a', linewidth=1.2, zorder=1)
    ax.scatter(raw, i, color='#245aa8', marker='o', s=22, zorder=2)
    ax.scatter(restored, i, color='#d56b28', marker='s', s=22, zorder=3)
ax.set_yticks(range(len(methods)), [m[1] for m in methods], fontsize=7)
ax.invert_yaxis()
ax.set_xlabel('Six-condition accuracy (%)')
ax.set_xlim(45, 84)
ax.grid(axis='x', color='#dddddd', linewidth=.55)
ax.set_axisbelow(True)
ax.scatter([], [], color='#245aa8', marker='o', label='Direct')
ax.scatter([], [], color='#d56b28', marker='s', label='DURA-LU')
ax.legend(frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(.5, 1.14), fontsize=7)
fig.savefig(OUT / 'report_restoration_transfer.pdf')
plt.close(fig)

source_results = pd.read_csv(ROOT / 'data/star_b_all_summary.csv')
restored = pd.read_csv(ROOT / 'data/phase1_restoration_setting.csv')
fig, ax = plt.subplots(figsize=(7.0, 3.25), layout='constrained')
source_names = [f'm{n}-natural' if n != 5 else 'm5-natural (common receivers)' for n in range(1, 7)]
for key, name, color, marker, style in methods:
    subset = source_results[(source_results.method == key) &
                            (source_results.population == 'cross_rx') &
                            (source_results.route == 'raw') &
                            (source_results.view == 'six_practical_mean')].set_index('setting')
    assert subset.index.is_unique
    subset = subset.loc[source_names]
    assert subset.n.eq(3).all() and subset['count'].eq(108000).all()
    ax.errorbar(range(1, 7), subset.accuracy_mean,
                yerr=subset.accuracy_sd, label=name, color=color, marker=marker,
                linestyle=style, linewidth=1.7 if key == 'PAMF' else 1.0,
                markersize=3.7, capsize=2, elinewidth=.6)
source_labels = ['1 source receiver'] + [f'{n} source receivers' for n in range(2, 7)]
subset = restored.set_index('data_setting').loc[source_labels]
assert subset.seed_n.eq(3).all() and subset.n_packets_per_scene.eq(108000).all()
ax.errorbar(range(1, 7), subset.accuracy_mean_pct, yerr=subset.accuracy_sd_pp,
            label='PAMF + DURA-LU', color='#245aa8', marker='s', linestyle='-',
            linewidth=1.7, markersize=3.7, capsize=2, elinewidth=.6)
ax.set_xticks(range(1, 7))
ax.set_xlabel('Number of source receivers')
ax.set_ylabel('Six-condition accuracy (%)')
ax.set_ylim(15, 90)
ax.grid(axis='y', color='#dddddd', linewidth=.55)
ax.set_axisbelow(True)
ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(.5, 1.36), frameon=False,
          columnspacing=1.1, handlelength=2.3, fontsize=7)
fig.savefig(OUT / 'report_source_receivers.pdf')
plt.close(fig)
