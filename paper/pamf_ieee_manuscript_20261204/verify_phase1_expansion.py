"""Check expanded Phase 1 tables against the packaged formal summaries."""
from pathlib import Path
import re
import pandas as pd

root = Path(__file__).resolve().parent
text = (root / 'main.tex').read_text(encoding='utf-8')

def rows(label):
    tail = text.split(r'\label{' + label + '}', 1)[1].split(r'\end{tabular}', 1)[0]
    result = [line.split(r'\\', 1)[0].split(' & ') for line in tail.splitlines() if ' & ' in line and r'\\' in line]
    return [[re.sub(r'\\textbf\{([^{}]*)\}', r'\1', cell) for cell in fields] for fields in result]

settings = pd.read_csv(root / 'data/phase1_cross_setting.csv')
common = pd.read_csv(root / 'data/phase1_source_receiver_common6.csv')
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
    assert len(fields) == 13, fields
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
    methods = [('RIEI', 'raw'), ('DRIFT', 'raw'), ('IB-RFF', 'raw'), ('SDG', 'raw'),
               ('STAR-RFFI B', 'raw'), ('PAMF', 'raw')]
    for index, (method, route) in zip(range(1, 13, 2), methods):
        row = all_summary[(all_summary.setting == star_setting) & (all_summary.method == method) &
                          (all_summary.population == 'cross_rx') & (all_summary.route == route) &
                          (all_summary.view == 'clean')]
        assert len(row) == 1 and row.iloc[0]['n'] == 3 and row.iloc[0]['count'] == expected_count, (setting, method, route)
        assert abs(float(fields[index]) - row.iloc[0].accuracy_mean) < 0.0051, (setting, method, route, fields[index])
        clean_checks += 1
assert checks == 60, checks
assert star_seen == set(star_settings), (star_seen, set(star_settings))
assert clean_checks == 72, clean_checks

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
data_settings = pd.read_csv(root / 'data/data_settings.csv')
# The main paper shows a five-row summary. Detailed receiver lists remain in the archive.
import ast
partitions = pd.read_csv(root / 'data/receiver_partitions.csv')
assert len(partitions) == 14 and not partitions.duplicated(['dataset', 'setting']).any()
mapping = pd.read_csv(root / 'data/receiver_id_mapping.csv')
aliases = {'1 source receiver': '1 source receivers', '5 source, common targets': 'Main split',
           '10 classes': '10-class / 16-source-receiver split'}
for row in partitions.itertuples(index=False):
    if row.setting == '1--6 sources, fixed budget':
        assert (row.classes, row.L, row.U, row.V) == (6, 1080, 10800, 1080)
        continue
    source, target = row.source_receivers.split(), row.target_receivers.split()
    assert not set(source).intersection(target)
    assert len(set(row.tx_ids.split())) == row.classes
    if row.dataset == 'LoRa':
        assert (len(source), len(target), row.classes, row.L, row.U, row.V) == (5, 15, 10, 2800, 25200, 12000)
        rx = pd.read_csv(root / 'data/lora_receiver_pairs.csv')
        assert set(target) == set(rx.Receiver)
    else:
        name = aliases.get(row.setting, row.setting)
        ref = data_settings.set_index('name').loc[name]
        ids = mapping[mapping.dataset == ('ManyRx' if row.classes == 10 else 'ManySig')].set_index('index').receiver_id
        assert source == ids.loc[ast.literal_eval(ref.source_receivers)].tolist(), name
        expected = ids.loc[ast.literal_eval(ref.target_receivers)].tolist()
        assert target == (expected[:6] if row.setting == '5 source, common targets' else expected), name
        assert (row.classes, row.L, row.U, row.V) == (ref.classes, ref.L, ref.U, ref.V), name
    checks += 6
summary_rows = {r[0]: r[1:] for r in rows('tab:data')}
for index, dataset in enumerate(('WiSig', 'LoRa')):
    ref = partitions[(partitions.dataset == dataset) & (partitions.setting == 'Main split')].iloc[0]
    counts = {'Transmitter classes': [ref.classes],
              'Source / target receivers': [len(ref.source_receivers.split()), len(ref.target_receivers.split())],
              'Labeled / unlabeled': [ref.L, ref.U], 'Source validation': [ref.V],
              'Cross-receiver test': [126000 if dataset == 'WiSig' else 30000]}
    for name, values in counts.items():
        assert [int(x.replace(',', '')) for x in summary_rows[name][index].split('/')] == values
        checks += 1
branches = pd.read_csv(root / 'data/branch_summary.csv')
branch_aliases = {'full three-view': 'Full three-view', 'without PA': 'w/o PA branch',
                  'without reference': 'w/o Reference response', 'without SIG-TIME': 'w/o SIG-TIME',
                  'without time coordinate': 'w/o Time coordinate',
                  'fixed traversal': 'Fixed temporal permutation',
                  'natural traversal': 'w/o Temporal permutation'}
assert len(rows('tab:ablation')) == 13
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
moments = branches.query("panel == 'Structure SSL' and variant == 'Moment pooling' and scene == 'six_practical_mean'")
assert len(moments) == 1 and f"{moments.iloc[0].accuracy_mean_pct:.2f}" in text
# The two additional parameter-matched controls are checked by verify_pamf.py.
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
summary = all_summary
fixed = summary[(summary.setting.str.match(r'receivers[1-6]-group[1-3]$')) &
                (summary.population == 'cross_rx') & (summary.route == 'raw') &
                (summary['view'] == 'six_practical_mean')]
for method in ('PAMF', 'STAR-RFFI B'):
    for n in range(1, 7):
        group = fixed[(fixed.method == method) & fixed.setting.str.startswith(f'receivers{n}-')]
        assert len(group) == (1 if n == 6 else 3), (method, n, len(group))
        assert group.setting.nunique() == len(group) and group.n.eq(1).all() and group['count'].eq(108000).all()
        checks += 1
pamf = fixed[fixed.method == 'PAMF']
def fixed_mean(count):
    return pamf[pamf.setting.str.startswith(f'receivers{count}-')].accuracy_mean.mean()
assert f"{fixed_mean(6)-fixed_mean(1):.2f} pp" in text
checks += 1
print(f'PASS: {checks} checks of settings, architecture, ablations and receiver groups, plus {clean_checks} clean results.')
