"""Check the manuscript's static resource table against its preserved sources."""
from pathlib import Path
import csv
import re

root = Path(__file__).resolve().parent
tex = (root / 'main.tex').read_text(encoding='utf-8')
body = tex.split(r'\label{tab:complexity}', 1)[1].split(r'\end{tabular}', 1)[0]
shown = {}
for line in body.splitlines():
    if ' & ' not in line or r'\\' not in line:
        continue
    line = line.split(r'\\', 1)[0]
    cells = [re.sub(r'\\textbf\{([^{}]+)\}', r'\1', s.strip()) for s in line.split(' & ')]
    if cells[0] == 'Model':
        continue
    assert len(cells) == 4 and cells[0] not in shown, cells
    shown[cells[0]] = cells[1:]

def number(value):
    return float(value.replace(',', ''))

with (root / 'evidence/architecture_efficiency_report_table28.csv').open(encoding='utf-8', newline='') as f:
    report = list(csv.DictReader(f))
renamed = {'PAMF-CE (Three-view)': 'PAMF', 'PAMF + DURA': 'PAMF+DURA'}
assert len(report) == 15
for row in report:
    name = renamed.get(row['network'], row['network'])
    params, mib, ops = map(number, shown.pop(name))
    assert params == int(row['parameters']), name
    assert abs(mib - float(row['fp32_weight_mib'])) < 0.0001, name
    assert abs(ops - float(row['counted_flops_m'])) < 0.0001, name
    assert abs(mib - params * 4 / 2**20) < 0.0051, name

assert not shown, shown
assert round((1 - 499944 / 3847430) * 100, 1) == 87.0
print('PASS: 15 reported architectures and parameter comparison match the source report')
