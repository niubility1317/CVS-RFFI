"""Check expanded Phase 1 tables against the packaged formal summaries."""
from pathlib import Path
import re
import pandas as pd

root = Path(__file__).resolve().parent
text = (root / 'main.tex').read_text(encoding='utf-8')
text += '\n' + (root / 'evidence/report_figure_source_tables.tex').read_text(encoding='utf-8')

def rows(label):
    tail = text.split(r'\label{' + label + '}', 1)[1].split(r'\end{tabular}', 1)[0]
    return [line.split(r'\\', 1)[0].split(' & ') for line in tail.splitlines() if ' & ' in line and r'\\' in line]

settings = pd.read_csv(root / 'data/phase1_cross_setting.csv')
common = pd.read_csv(root / 'data/phase1_source_receiver_common6.csv')
restored_settings = pd.read_csv(root / 'data/phase1_restoration_setting.csv')
method_order = ['RIEI + PL', 'DRIFT + PL', 'IB-RFF + PL', 'SDG + PL', 'PAMF']
checks = 0
for fields in rows('tab:settings'):
    if len(fields) != 7 or fields[0] == 'Setting':
        continue
    setting = fields[0].replace(r'\%', '%').replace('10 classes', '10-class setting')
    d = common if setting == '5 source receivers' else settings
    for method, value in zip(method_order, fields[1:6]):
        match = d[(d.data_setting == setting) & (d.method == method)]
        assert len(match) == 1, (setting, method, len(match))
        assert abs(float(value) - match.iloc[0].accuracy_mean_pct) < 0.0051, (setting, method, value)
        checks += 1
    match = restored_settings[restored_settings.data_setting == setting]
    assert len(match) == 1, (setting, len(match))
    assert abs(float(fields[6]) - match.iloc[0].accuracy_mean_pct) < 0.0051, (setting, fields[6])
    checks += 1
assert checks == 72, checks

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
assert checks == 92, checks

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
assert checks == 137, checks

transfer = pd.read_csv(root / 'data/star_b_method_columns.csv')
transfer = transfer[(transfer.setting == 'F0') & (transfer.population == 'cross_rx') & (transfer.view == 'six_practical_mean')]
transfer_names = {'RIEI + PL': 'RIEI', 'DRIFT + PL': 'DRIFT', 'IB-RFF + PL': 'IB-RFF',
                  'SDG + PL': 'SDG', 'Receiver-agnostic RFFI': 'Receiver-Agnostic RFFI',
                  'STAR': 'STAR-RFFI B'}
for fields in rows('tab:transfer'):
    if len(fields) != 3 or fields[0] == 'Identifier':
        continue
    name = transfer_names.get(fields[0], fields[0])
    for route, value in zip(('raw', 'DURA-LU'), fields[1:]):
        match = transfer[transfer.route == route]
        assert len(match) == 1
        assert abs(float(value) - match.iloc[0][name]) < 0.0051, (name, route, value)
        checks += 1
assert checks == 151, checks

conditions = pd.read_csv(root / 'data/star_b_method_columns.csv')
conditions = conditions[(conditions.setting == 'F0') & (conditions.population == 'cross_rx') & (conditions.route == 'raw')]
views = ['practical_high', 'practical_mid', 'practical_low_suburban', 'practical_high_urban', 'practical_mid_urban', 'practical_low_urban']
for fields in rows('tab:conditions'):
    if len(fields) != 7 or fields[0] == 'Identifier':
        continue
    name = transfer_names.get(fields[0], fields[0])
    for view, value in zip(views, fields[1:]):
        match = conditions[conditions.view == view]
        assert len(match) == 1
        assert abs(float(value) - match.iloc[0][name]) < 0.0051, (name, view, value)
        checks += 1
assert checks == 193, checks

classes = pd.read_csv(root / 'data/low_urban_per_class.csv')
assert len(classes) == 36 and classes.true_count.eq(21000).all()
for fields in rows('tab:tx_recall'):
    if len(fields) != 3 or fields[0] == 'Transmitter':
        continue
    for route, value in zip(('raw', 'DURA-LU'), fields[1:]):
        match = classes[(classes.transmitter == fields[0]) & (classes.readout == route)]
        assert len(match) == 3 and match.model_seed.nunique() == 3
        mean, sd = map(float, re.findall(r'\d+\.\d+', value))
        assert abs(mean - match.recall_pct.mean()) < 0.00500001, (fields[0], route, mean)
        assert abs(sd - match.recall_pct.std(ddof=1)) < 0.00500001, (fields[0], route, sd)
        checks += 2
assert checks == 217, checks

data_settings = pd.read_csv(root / 'data/data_settings.csv')
aliases = {'Receiver split 1 or 2': 'Receiver split 1', '1 source receiver': '1 source receivers',
           '5 source, common targets': 'Main split',
           '10 classes': '10-class / 16-source-receiver split'}
import ast
for fields in rows('tab:data'):
    if len(fields) != 6 or fields[0] == 'Setting':
        continue
    name = aliases.get(fields[0].replace(r'\%', '%'), fields[0].replace(r'\%', '%'))
    match = data_settings[data_settings.name == name]
    assert len(match) == 1, name
    row = match.iloc[0]
    expected = [int(row.classes), len(ast.literal_eval(row.source_receivers)),
                len(ast.literal_eval(row.target_receivers)), int(row.L), int(row.U), int(row.V)]
    if fields[0] == '5 source, common targets':
        expected[2] = 6
    shown = [int(fields[1]), int(fields[2]), int(fields[3])]
    shown += [int(v.replace(',', '').strip()) for v in fields[4].split('/')]
    shown += [int(fields[5].replace(',', ''))]
    assert shown == expected, (name, shown, expected)
    checks += 6
assert checks == 283, checks

summary = pd.read_csv(root / 'data/star_b_all_summary.csv')
summary = summary[(summary.setting == 'F0') & (summary.population == 'cross_rx') & (summary.route == 'raw')]
for fields in rows('tab:main'):
    if len(fields) != 4 or fields[0] == 'Identifier':
        continue
    name = transfer_names.get(fields[0], fields[0])
    clean = summary[(summary.method == name) & (summary['view'] == 'clean')]
    six = summary[(summary.method == name) & (summary['view'] == 'six_practical_mean')]
    assert len(clean) == len(six) == 1, name
    actual = [clean.iloc[0].accuracy_mean, clean.iloc[0].accuracy_sd,
              six.iloc[0].accuracy_mean, six.iloc[0].accuracy_sd,
              six.iloc[0].macro_f1_mean, six.iloc[0].macro_f1_sd]
    shown = [float(v) for cell in fields[1:] for v in re.findall(r'\d+\.\d+', cell)]
    assert len(shown) == 6
    for x, y in zip(shown, actual):
        assert abs(x - y) < 0.0051, (name, x, y)
        checks += 1
assert checks == 325, checks

branches = pd.read_csv(root / 'data/branch_summary.csv')
branch_aliases = {'full three-view': 'Full three-view', 'without PA': 'w/o PA branch',
                  'without reference': 'w/o Reference response', 'without SIG-TIME': 'w/o SIG-TIME',
                  'without time coordinate': 'w/o Time coordinate'}
for fields in rows('tab:ablation'):
    if len(fields) != 3 or fields[0] == 'Regime and structure':
        continue
    regime, structure = fields[0].split(', ', 1)
    variant = branch_aliases[structure]
    panel = 'Structure CE' if regime == 'CE' else ('Current factorial' if structure == 'full three-view' else 'Structure SSL')
    for scene, value in zip(('clean', 'six_practical_mean'), fields[1:]):
        match = branches[(branches.panel == panel) & (branches.variant == variant) & (branches.scene == scene)]
        assert len(match) == 1, (panel, variant, scene)
        mean, sd = map(float, re.findall(r'\d+\.\d+', value))
        assert abs(mean - match.iloc[0].accuracy_mean_pct) < 0.0051
        assert abs(sd - match.iloc[0].accuracy_sd_pp) < 0.0051
        checks += 2
assert checks == 365, checks
print(f'PASS: {checks} expanded table values matched formal summaries')
