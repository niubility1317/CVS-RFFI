"""Check expanded Phase 1 tables against the packaged formal summaries."""
from pathlib import Path
import re
import pandas as pd

root = Path(__file__).resolve().parent
text = (root / 'main.tex').read_text(encoding='utf-8')

def rows(label):
    tail = text.split(r'\label{' + label + '}', 1)[1].split(r'\end{tabular}', 1)[0]
    return [line.removesuffix(r'\\').split(' & ') for line in tail.splitlines() if ' & ' in line and line.endswith(r'\\')]

settings = pd.read_csv(root / 'data/phase1_cross_setting.csv')
common = pd.read_csv(root / 'data/phase1_source_receiver_common6.csv')
method_order = ['RIEI + PL', 'DRIFT + PL', 'IB-RFF + PL', 'SDG + PL', 'PAMF']
checks = 0
for fields in rows('tab:settings'):
    if len(fields) != 6 or fields[0] == 'Setting':
        continue
    setting = fields[0].replace(r'\%', '%').replace('10 classes', '10-class setting')
    d = common if setting == '5 source receivers' else settings
    for method, value in zip(method_order, fields[1:]):
        match = d[(d.data_setting == setting) & (d.method == method)]
        assert len(match) == 1, (setting, method, len(match))
        assert abs(float(value) - match.iloc[0].accuracy_mean_pct) < 0.0051, (setting, method, value)
        checks += 1
assert checks == 60, checks

factorial = pd.read_csv(root / 'data/phase1_factorial.csv')
for fields in rows('tab:factorial'):
    if len(fields) != 5 or fields[0] in ('Method', ''):
        continue
    name = fields[0]
    sup = 'PAMF-Sup' if name == 'PAMF' else name + ' Sup'
    pl = 'PAMF-PL' if name == 'PAMF' else name + ' + PL'
    for value, (method, aug) in zip(fields[1:], [(sup, False), (pl, False), (sup, True), (pl, True)]):
        match = factorial[(factorial.method == method) & (factorial.channel_augmentation == aug)]
        assert len(match) == 1, (method, aug, len(match))
        assert abs(float(value) - match.iloc[0].accuracy_mean_pct) < 0.0051, (method, aug, value)
        checks += 1
assert checks == 80, checks

architecture = pd.read_csv(root / 'data/phase1_architecture_e200.csv')
aliases = {'BiLSTM, 3 layers': 'BiLSTM (3 layers)', 'Transformer, 6 layers': 'Transformer (6 layers)',
           'PAMF-CE without SIG-TIME': 'PAMF-CE w/o SIG-TIME', 'PAMF-CE, single view': 'PAMF-CE (Single-view)',
           'PAMF-CE, three views': 'PAMF-CE (Three-view)'}
for fields in rows('tab:architectures'):
    if len(fields) != 3 or fields[0] == 'Network':
        continue
    name = aliases.get(fields[0], fields[0])
    match = architecture[(architecture.network == name) & (architecture.test == 'cross_both')]
    assert len(match) == 1, (name, len(match))
    mean, sd = map(float, re.findall(r'\d+\.\d+', fields[2]))
    assert abs(float(fields[1]) - match.iloc[0].total_parameters / 1e6) < 0.00051, name
    assert abs(mean - match.iloc[0].accuracy_mean_pct) < 0.0051, name
    assert abs(sd - match.iloc[0].accuracy_sd_pp) < 0.0051, name
    checks += 3
assert checks == 125, checks

transfer = pd.read_csv(root / 'data/star_b_method_columns.csv')
transfer = transfer[(transfer.setting == 'F0') & (transfer.population == 'cross_rx') & (transfer.view == 'six_practical_mean')]
transfer_names = {'RIEI + PL': 'RIEI', 'DRIFT + PL': 'DRIFT', 'IB-RFF + PL': 'IB-RFF',
                  'SDG + PL': 'SDG', 'Receiver-agnostic RFFI': 'Receiver-Agnostic RFFI'}
for fields in rows('tab:transfer'):
    if len(fields) != 3 or fields[0] == 'Identifier':
        continue
    name = transfer_names.get(fields[0], fields[0])
    for route, value in zip(('raw', 'DURA-LU'), fields[1:]):
        match = transfer[transfer.route == route]
        assert len(match) == 1
        assert abs(float(value) - match.iloc[0][name]) < 0.0051, (name, route, value)
        checks += 1
assert checks == 141, checks
print(f'PASS: {checks} expanded table values matched formal summaries')
