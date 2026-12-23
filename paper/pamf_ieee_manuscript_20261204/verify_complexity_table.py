"""Cross-check the printed architecture table against independent seed and resource tables."""
from pathlib import Path
import re

import numpy as np
import pandas as pd


root = Path(__file__).resolve().parent
data = root / 'data'
tex = (root / 'main.tex').read_text(encoding='utf8')
assert 'figures/architecture_joint.pdf' in tex
body = tex.split(r'\label{tab:architectures}', 1)[1].split(r'\end{tabular}', 1)[0]
rows = [line.split(' & ') for line in body.splitlines()
        if ' & ' in line and not line.startswith('Architecture &')]
assert len(rows) == 15
shown = pd.read_csv(data / 'architecture_joint.csv').set_index('model')
assert shown.index.is_unique
assert len(shown) == 15 and list(shown.index[:3]) == ['PAMF-CE', 'ResNet-18-S', 'CVCNN']
assert shown.accuracy.iloc[3:].is_monotonic_decreasing
costs = pd.read_csv(root / 'evidence/architecture_efficiency_report_table28.csv').set_index('network')
scores = pd.read_csv(data / 'report_architecture_crossrx_seeds.csv')
original = {'PAMF-CE (Three-view)', *shown.index[3:]}
scores = scores[scores.category.isin(original)]
assert len(scores) == 13 * 2 * 8
matched = pd.read_csv(data / 'matched_ce_summary.csv').query("test == 'cross_rx'").set_index('model')
for name, cells in zip(shown.index, rows, strict=True):
    r = shown.loc[name]
    assert re.sub(r'\\textbf\{([^}]+)\}', r'\1', cells[0]) == name
    entries = [float(v) for cell in cells[1:] for v in re.findall(r'\d+(?:\.\d+)?', cell.replace(',', ''))]
    np.testing.assert_allclose(entries, r.to_numpy(dtype=float), atol=.00501, rtol=0, err_msg=name)
    if name in shown.index[:3]:
        source = matched.loc['ResNet-18-1D-Small' if name == 'ResNet-18-S' else name]
        assert r.parameters == source.parameters
        assert abs(r.module_2macs_M - source.module_2macs_M) < 1.e-6
    if name in ('ResNet-18-S', 'CVCNN'):
        continue
    key = 'PAMF-CE (Three-view)' if name == 'PAMF-CE' else name
    cost = costs.loc[key]
    assert r.parameters == cost.parameters
    assert abs(r.parameters * 4 / 2**20 - cost.fp32_weight_mib) < .0051
    assert abs(r.module_2macs_M - cost.counted_flops_m) < .0051
    for panel, metric in [('a', 'accuracy'), ('b', 'macro_f1')]:
        values = scores[(scores.category == key) & (scores.panel == panel)]
        assert len(values) == values.model_seed.nunique() == 8
        np.testing.assert_allclose([r[metric], r[metric + '_sd']],
                                   [values.value.mean(), values.value.std()], atol=1.e-7, rtol=0)
print('PASS: 15 printed architecture rows, including both matched controls and 13 original cost records.')
