"""Check expanded Phase 1 tables against the packaged formal summaries."""
from pathlib import Path
import re
import pandas as pd

root = Path(__file__).resolve().parent
text = (root / 'main.tex').read_text(encoding='utf-8')
text += '\n' + (root / 'evidence/report_figure_source_tables.tex').read_text(encoding='utf-8')

def rows(label):
    tail = text.split(r'\label{' + label + '}', 1)[1].split(r'\end{tabular}', 1)[0]
    result = [line.split(r'\\', 1)[0].split(' & ') for line in tail.splitlines() if ' & ' in line and r'\\' in line]
    return [[re.sub(r'\\textbf\{([^{}]*)\}', r'\1', cell) for cell in fields] for fields in result]

settings = pd.read_csv(root / 'data/phase1_cross_setting.csv')
common = pd.read_csv(root / 'data/phase1_source_receiver_common6.csv')
restored_settings = pd.read_csv(root / 'data/phase1_restoration_setting.csv')
method_order = ['RIEI + PL', 'DRIFT + PL', 'IB-RFF + PL', 'SDG + PL', 'PAMF']
all_summary = pd.read_csv(root / 'data/star_b_all_summary.csv')
star_summary = all_summary[(all_summary.method == 'STAR-RFFI B') &
                           (all_summary.population == 'cross_rx') &
                           (all_summary.route == 'raw') &
                           (all_summary.view == 'six_practical_mean')]
star_settings = {
    'Main split': ('F0', 126000),
    'Receiver split 1': ('F1_rx_repartition_r01', 126000),
    'Receiver split 2': ('F2_rx_repartition_r01', 126000),
    '1% labeled': ('label01', 126000),
    '5% labeled': ('label05', 126000),
    '10-class setting': ('ManyRx', 92597),
    '1 source receiver': ('m1-natural', 108000),
    '2 source receivers': ('m2-natural', 108000),
    '3 source receivers': ('m3-natural', 108000),
    '4 source receivers': ('m4-natural', 108000),
    '5 source receivers': ('m5-natural (common receivers)', 108000),
    '6 source receivers': ('m6-natural', 108000),
}
star_seen = set()
checks = 0
clean_checks = 0
for fields in rows('tab:settings'):
    if fields[0] == 'Setting' or fields[0].startswith('&'):
        continue
    assert len(fields) == 15, fields
    setting = fields[0].replace(r'\%', '%').replace('10 classes', '10-class setting')
    d = common if setting == '5 source receivers' else settings
    for method, value in zip(method_order, [fields[i] for i in (2, 4, 6, 8, 12)]):
        match = d[(d.data_setting == setting) & (d.method == method)]
        assert len(match) == 1, (setting, method, len(match))
        assert abs(float(value) - match.iloc[0].accuracy_mean_pct) < 0.0051, (setting, method, value)
        checks += 1
    star_setting, expected_count = star_settings[setting]
    star = star_summary[star_summary.setting == star_setting]
    assert len(star) == 1 and star.iloc[0]['n'] == 3 and star.iloc[0]['count'] == expected_count, setting
    assert abs(float(fields[10]) - star.iloc[0].accuracy_mean) < 0.0051, (setting, fields[10])
    assert setting not in star_seen, setting
    star_seen.add(setting)
    match = restored_settings[restored_settings.data_setting == setting]
    assert len(match) == 1, (setting, len(match))
    assert abs(float(fields[14]) - match.iloc[0].accuracy_mean_pct) < 0.0051, (setting, fields[14])
    checks += 1
    methods = [('RIEI', 'raw'), ('DRIFT', 'raw'), ('IB-RFF', 'raw'), ('SDG', 'raw'),
               ('STAR-RFFI B', 'raw'), ('PAMF', 'raw'), ('PAMF', 'DURA-LU')]
    for index, (method, route) in zip(range(1, 15, 2), methods):
        row = all_summary[(all_summary.setting == star_setting) & (all_summary.method == method) &
                          (all_summary.population == 'cross_rx') & (all_summary.route == route) &
                          (all_summary.view == 'clean')]
        assert len(row) == 1 and row.iloc[0]['n'] == 3 and row.iloc[0]['count'] == expected_count, (setting, method, route)
        assert abs(float(fields[index]) - row.iloc[0].accuracy_mean) < 0.0051, (setting, method, route, fields[index])
        clean_checks += 1
assert checks == 72, checks
assert star_seen == set(star_settings), (star_seen, set(star_settings))
assert clean_checks == 84, clean_checks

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
assert checks == 106, checks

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
assert checks == 148, checks

classes = pd.read_csv(root / 'data/low_urban_per_class.csv')
assert len(classes) == 36 and classes.true_count.eq(21000).all()
passage = text.split('The aggregate U-L gain is uneven across transmitters.', 1)[1].split('\n\n', 1)[0]
extracted = {}
for tx in ('6-15', '8-20'):
    found = re.search(re.escape(tx) + r' from (\d+\.\d+)\\% to (\d+\.\d+)\\%', passage)
    assert found, tx
    extracted[(tx, 'raw')], extracted[(tx, 'DURA-LU')] = map(float, found.groups())
found = re.search(r'recall for 14-7 is (\d+\.\d+)\\%', passage)
assert found
extracted[('14-7', 'DURA-LU')] = float(found.group(1))
for (tx, route), displayed in extracted.items():
    match = classes[(classes.transmitter == tx) & (classes.readout == route)]
    assert len(match) == 3 and match.model_seed.nunique() == 3
    assert abs(displayed - match.recall_pct.mean()) < 0.00500001, (tx, route, displayed)
    checks += 1
means = classes.groupby(['transmitter', 'readout']).recall_pct.mean().unstack()
assert (means['DURA-LU'] > means['raw']).sum() == 5
assert 'five classes' in passage
checks += 1
assert checks == 154, checks

data_settings = pd.read_csv(root / 'data/data_settings.csv')
aliases = {'1 source receiver': '1 source receivers',
           '5 source, common targets': 'Main split',
           '10 classes': '10-class / 16-source-receiver split'}
import ast
key_line = text.split('Receiver keys (WiSig IDs): ', 1)[1].split(r'\\', 1)[0]
receiver_keys = dict(re.findall(r'\b([st][1-7])=(\d+-\d+)', key_line))
assert set(receiver_keys) == {*(f's{i}' for i in range(1, 7)), *(f't{i}' for i in range(1, 8))}
for key in ('S10', 'T10'):
    line = text.split(key + '=', 1)[1].splitlines()[0].split(r'\\', 1)[0].rstrip('.')
    receiver_keys[key] = [value.strip() for value in line.split(',')]
    assert len(receiver_keys[key]) == 16

def receiver_ids(cell):
    if cell in ('S10', 'T10'):
        return receiver_keys[cell]
    return [receiver_keys[key.strip()] for key in cell.split(',')]

data_seen = set()
for fields in rows('tab:data'):
    if len(fields) != 6 or fields[0] == 'Setting':
        continue
    if fields[0] == '1--6 sources, fixed budget':
        # User-supplied PAMF domain-generalization report, Table 22 and its note.
        assert fields[1:] == ['multiple combinations', 'six receivers', '6', '1,080 / 10,800', '1,080'], fields
        checks += 6
        data_seen.add(fields[0])
        continue
    name = aliases.get(fields[0].replace(r'\%', '%'), fields[0].replace(r'\%', '%'))
    match = data_settings[data_settings.name == name]
    assert len(match) == 1, name
    row = match.iloc[0]
    expected = [int(row.classes), len(ast.literal_eval(row.source_receivers)),
                len(ast.literal_eval(row.target_receivers)), int(row.L), int(row.U), int(row.V)]
    if fields[0] == '5 source, common targets':
        expected[2] = 6
    shown = [int(fields[3]), len(receiver_ids(fields[1])), len(receiver_ids(fields[2]))]
    shown += [int(v.replace(',', '').strip()) for v in fields[4].split('/')]
    shown += [int(fields[5].replace(',', ''))]
    assert shown == expected, (name, shown, expected)
    checks += 6
    data_seen.add(fields[0])
assert len(data_seen) == 13, data_seen
assert checks == 232, checks

summary = pd.read_csv(root / 'data/star_b_all_summary.csv')
for fields in rows('tab:main'):
    if len(fields) != 4 or fields[0] == 'Identifier':
        continue
    name = transfer_names.get(fields[0], fields[0])
    route = 'DURA-LU' if name == 'PAMF+DURA' else 'raw'
    if name == 'PAMF+DURA':
        name = 'PAMF'
    m = summary[(summary.setting == 'F0') & (summary.population == 'cross_rx') & (summary.route == route)]
    clean = m[(m.method == name) & (m['view'] == 'clean')]
    six = m[(m.method == name) & (m['view'] == 'six_practical_mean')]
    assert len(clean) == len(six) == 1, name
    actual = [clean.iloc[0].accuracy_mean, clean.iloc[0].accuracy_sd,
              six.iloc[0].accuracy_mean, six.iloc[0].accuracy_sd,
              six.iloc[0].macro_f1_mean, six.iloc[0].macro_f1_sd]
    shown = [float(v) for cell in fields[1:] for v in re.findall(r'\d+\.\d+', cell)]
    assert len(shown) == 6
    for x, y in zip(shown, actual):
        assert abs(x - y) < 0.0051, (name, x, y)
        checks += 1
assert checks == 280, checks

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
assert checks == 320, checks

# Verify displayed hardware receiver identifiers against both dataset mappings.
mapping = pd.read_csv(root / 'data/receiver_id_mapping.csv')
receiver_specs = {
    'Main split': ('Main split', 'ManySig', None),
    r'1\% labeled': ('1% labeled', 'ManySig', None),
    r'5\% labeled': ('5% labeled', 'ManySig', None),
    'Receiver split 1': ('Receiver split 1', 'ManySig', None),
    'Receiver split 2': ('Receiver split 2', 'ManySig', None),
    '1 source receiver': ('1 source receivers', 'ManySig', None),
    '2 source receivers': ('2 source receivers', 'ManySig', None),
    '3 source receivers': ('3 source receivers', 'ManySig', None),
    '4 source receivers': ('4 source receivers', 'ManySig', None),
    '5 source, common targets': ('Main split', 'ManySig', 'common'),
    '6 source receivers': ('6 source receivers', 'ManySig', None),
    '10 classes': ('10-class / 16-source-receiver split', 'ManyRx', None),
}
seen = set()
for fields in rows('tab:data'):
    if fields[0] in ('Setting', '1--6 sources, fixed budget'):
        continue
    assert len(fields) == 6 and fields[0] in receiver_specs, fields
    setting, dataset, part = receiver_specs[fields[0]]
    row = data_settings.set_index('name').loc[setting]
    source = ast.literal_eval(row.source_receivers)
    target = ast.literal_eval(row.target_receivers)
    if part == 'common':
        target = target[:6]
    labels = mapping[mapping.dataset == dataset].set_index('index').receiver_id
    assert receiver_ids(fields[1]) == labels.loc[source].tolist(), fields[0]
    assert receiver_ids(fields[2]) == labels.loc[target].tolist(), fields[0]
    assert int(fields[3]) == int(row.classes), fields[0]
    checks += 3
    seen.add(fields[0])
assert seen == set(receiver_specs)
assert checks == 356, checks

# The report figure contains the three-view PAMF and twelve generic networks.
plot = pd.read_csv(root / 'data/report_architecture_crossrx.csv')
seeds = pd.read_csv(root / 'data/report_architecture_crossrx_seeds.csv')
excluded = {'PAMF-CE (Single-view)', 'PAMF-CE w/o SIG-TIME'}
plot = plot[~plot.category.isin(excluded)]
assert len(plot) == 26 and plot.seed_n.eq(8).all() and plot.n.eq(126000).all()
assert plot.test.eq('cross_rx').all()
for row in plot.itertuples(index=False):
    values = seeds[(seeds.panel == row.panel) & (seeds.category == row.category)]
    assert len(values) == 8 and values.model_seed.nunique() == 8, (row.panel, row.category)
    assert abs(values.value.mean() - row.estimate) < 1e-9, (row.panel, row.category)
    assert abs(values.value.std(ddof=1) - row.sd) < 1e-9, (row.panel, row.category)
    checks += 2
assert checks == 408, checks

# The fixed-budget comparison is a single model seed per source combination.
# Group counts and the common six-target evaluation size are checked per count.
fixed = summary[(summary.setting.str.match(r'receivers[1-6]-group[1-3]$')) &
                (summary.population == 'cross_rx') & (summary.route == 'raw') &
                (summary['view'] == 'six_practical_mean')]
fixed_passage = text.split('To examine receiver diversity under a fixed sample budget,', 1)[1].split('\n\n', 1)[0]
for method in ('PAMF', 'STAR-RFFI B'):
    for n in range(1, 7):
        group = fixed[(fixed.method == method) & fixed.setting.str.startswith(f'receivers{n}-')]
        assert len(group) == (1 if n == 6 else 3), (method, n, len(group))
        assert group.setting.nunique() == len(group) and group.n.eq(1).all() and group['count'].eq(108000).all()
        checks += 1
    pattern = (r'PAMF rises from (\d+\.\d+)\\% with one source to (\d+\.\d+)\\% with six'
               if method == 'PAMF' else r'STAR reaches (\d+\.\d+)\\% and (\d+\.\d+)\\%')
    found = re.search(pattern, fixed_passage)
    assert found, method
    for n, displayed in zip((1, 6), map(float, found.groups())):
        group = fixed[(fixed.method == method) & fixed.setting.str.startswith(f'receivers{n}-')]
        assert abs(group.accuracy_mean.mean() - displayed) < 0.0051, (method, n)
        checks += 1
assert checks == 424, checks
print(f'PASS: {checks} expanded checks, {len(star_seen)} STAR settings, and {clean_checks} clean values matched formal summaries')
