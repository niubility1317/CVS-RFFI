"""Check the new manuscript comparisons against their packaged result records."""
import csv
import json
import re
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / 'evidence'
TEXT = (ROOT / 'main.tex').read_text(encoding='utf-8')
CHECKS = 0


def load_json(name):
    return json.loads((EVIDENCE / name).read_text(encoding='utf-8'))


def load_csv(name):
    with (EVIDENCE / name).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def one(rows, **filters):
    found = [row for row in rows if all(str(row[k]) == str(v) for k, v in filters.items())]
    assert len(found) == 1, (filters, len(found))
    return found[0]


def approx(shown, actual, context):
    global CHECKS
    assert abs(float(shown) - float(actual)) < 0.0051, (context, shown, actual)
    CHECKS += 1


def table(label):
    block = TEXT.split(r'\label{' + label + '}', 1)[1].split(r'\end{tabular}', 1)[0]
    result = {}
    for line in block.splitlines():
        if ' & ' not in line or r'\\' not in line:
            continue
        fields = line.split(r'\\', 1)[0].split(' & ')
        fields = [re.sub(r'\\textbf\{([^{}]*)\}', r'\1', cell).strip() for cell in fields]
        result[fields[0]] = fields[1:]
    return result


def passage(start):
    return TEXT.split(start, 1)[1].split('\n\n', 1)[0]


# Stage outputs: three identifier seeds share one fitted restorer and records.
cohort = load_json('supplement_dura_cohort_3seeds.json')
assert cohort['status'] == 'ANALYZED' and cohort['shared_restorer'] is True
assert len(set(cohort['model_seeds'])) == 3 and cohort['population_counts']['cross_rx'] == 126000
stages = table('tab:stages')
stage_names = {'Direct': 'raw', 'Internal coarse': 'coarse', 'First-stage intermediate': 'one_stage',
               'CoarseOnly': 'trained_single', 'Two DURA stages': 'DURA-LU'}
stage_views = ('clean', 'six_practical_mean', 'practical_low_urban')
for label, readout in stage_names.items():
    assert len(stages[label]) == len(stage_views)
    for displayed, view in zip(stages[label], stage_views):
        result = one(cohort['rows'], test='cross_rx', readout=readout, view=view)
        assert result['seeds'] == len(cohort['model_seeds'])
        approx(displayed, result['accuracy_pct'], (label, view))
stage_mean = lambda route: one(cohort['rows'], test='cross_rx', readout=route,
                               view='six_practical_mean')['accuracy_pct']
stage_narrative = passage(r'Table~\ref{tab:stages} separates the restoration outputs.')
match = re.search(r'first-stage intermediate output by (\d+\.\d+) pp.*?CoarseOnly output by (\d+\.\d+) pp', stage_narrative)
assert match, 'stage differences'
approx(match.group(1), stage_mean('DURA-LU') - stage_mean('one_stage'), 'two versus one stage')
approx(match.group(2), stage_mean('DURA-LU') - stage_mean('trained_single'), 'two stages versus CoarseOnly')
coarse_claim = re.search(r'internal coarse estimate alone yields (\d+\.\d+)\\%', stage_narrative)
assert coarse_claim, 'coarse intermediate accuracy'
approx(coarse_claim.group(1), stage_mean('coarse'), 'coarse intermediate')

# New prose compares PAMF to the user-specified STAR B training configuration.
with (ROOT / 'data/star_b_all_summary.csv').open(encoding='utf-8-sig', newline='') as stream:
    star_results = list(csv.DictReader(stream))
settings_text = passage(r'Table~\ref{tab:settings} examines receiver partitions')
settings_values = re.findall(r'(\d+\.\d+)\\%', settings_text)
settings_claims = [
    ('F1_rx_repartition_r01', 'PAMF'), ('F2_rx_repartition_r01', 'PAMF'),
    ('F1_rx_repartition_r01', 'STAR-RFFI B'), ('F2_rx_repartition_r01', 'STAR-RFFI B'),
    ('label01', 'PAMF'), ('label05', 'PAMF'), ('label01', 'STAR-RFFI B'),
    ('label05', 'STAR-RFFI B'), ('ManyRx', 'PAMF'), ('ManyRx', 'STAR-RFFI B')]
assert len(settings_values) == len(settings_claims), settings_values
for shown, (setting, method) in zip(settings_values, settings_claims):
    result = one(star_results, setting=setting, method=method, population='cross_rx',
                 route='raw', view='six_practical_mean')
    assert result['n'] == '3'
    approx(shown, result['accuracy_mean'], (setting, method, 'narrative'))

# Held-out receiver: main manuscript uses only PAMF paths. STAR in the source
# summary is a distinct A-group variant and must not be used as STAR B.
held = load_json('supplement_heldrx24_summary.json')
assert held['status'] == 'ANALYZED' and held['receiver'] == '24-12'
assert held['truth_last'] is True and held['target_feedback_forbidden'] is True
assert len(held['class_counts']) == 6 and sum(held['class_counts'].values()) == 20216
assert held['class_counts']['14-10'] == 21
held_table = table('tab:heldrx')
assert set(held_table) - {'System'} == {'PAMF', 'PAMF+DURA'}
for label, route in {'PAMF': 'PAMF', 'PAMF+DURA': 'PAMF_DURA'}.items():
    clean = one(held['rows'], route=route, view='clean')
    six = one(held['rows'], route=route, view='six_practical_mean')
    assert clean['count'] == six['count'] == sum(held['class_counts'].values())
    for shown, value, metric in zip(held_table[label],
                                     (clean['macro_accuracy'], six['macro_accuracy'], six['accuracy']),
                                     ('clean macro', 'six macro', 'six weighted')):
        approx(shown, 100 * value, (label, metric))
held_text = passage(r'As shown in Table~\ref{tab:heldrx},')
diff = re.search(r'accuracy by (\d+\.\d+) pp, while clean macro accuracy falls by (\d+\.\d+) pp', held_text)
assert diff, 'heldout paired differences'
raw_six = one(held['rows'], route='PAMF', view='six_practical_mean')['macro_accuracy']
dura_six = one(held['rows'], route='PAMF_DURA', view='six_practical_mean')['macro_accuracy']
raw_clean = one(held['rows'], route='PAMF', view='clean')['macro_accuracy']
dura_clean = one(held['rows'], route='PAMF_DURA', view='clean')['macro_accuracy']
approx(diff.group(1), 100 * (dura_six - raw_six), 'heldout six-condition gain')
approx(diff.group(2), 100 * (raw_clean - dura_clean), 'heldout clean loss')
tx_match = re.search(r'for 8-20, six-condition recall decreases from (\d+\.\d+)\\% to (\d+\.\d+)\\%', held_text)
assert tx_match, 'heldout transmitter recall'
held_rows = load_csv('supplement_heldrx24_scores.csv')
for value, route in zip(tx_match.groups(), ('PAMF', 'PAMF_DURA')):
    records = [r for r in held_rows if r['dimension'] == 'transmitter' and r['stratum'] == '8-20'
               and r['route'] == route and r['view'].startswith('practical_')]
    assert len(records) == 6 and {int(r['count']) for r in records} == {held['class_counts']['8-20']}
    approx(value, 100 * mean(float(r['accuracy']) for r in records), ('heldout 8-20', route))

# Paired training controls retain their actual temporal orders and shared DURA.
permission = load_csv('supplement_permission.csv')
controls = table('tab:training_dura')
routes = {'Supervised': ('PAMF-Sup', 'Permuted'), 'Ordinary PL': ('PAMF-PL', 'Natural'),
          'Complete PAMF': ('PAMF', 'Permuted')}
for label, (method, order) in routes.items():
    assert len(controls[label]) == 2 * len(stage_views), (label, controls[label])
    for index, view in enumerate(stage_views):
        values = controls[label][2 * index:2 * index + 2]
        for shown, route in zip(values, ('raw', 'DURA-LU')):
            result = one(permission, method=method, temporal_order=order, test='cross_rx',
                         scene=view, dimension='overall', readout=route)
            assert result['seed_n'] == '3' and result['n_packets_per_scene'] == '126000'
            approx(shown, result['accuracy_mean_pct'], (label, view, route))
def control_value(method, order, scene, route):
    return float(one(permission, method=method, temporal_order=order, test='cross_rx',
                     scene=scene, dimension='overall', readout=route)['accuracy_mean_pct'])

clean_text = passage(r'Table~\ref{tab:training_dura} compares the training controls')
clean_values = re.findall(r'(\d+\.\d+)\\%', clean_text)
clean_claims = [('PAMF-Sup', 'Permuted', 'raw'), ('PAMF', 'Permuted', 'raw'),
                ('PAMF-Sup', 'Permuted', 'DURA-LU'), ('PAMF', 'Permuted', 'DURA-LU')]
assert len(clean_values) == len(clean_claims), clean_values
for shown, (method, order, route) in zip(clean_values, clean_claims):
    approx(shown, control_value(method, order, 'clean', route), (method, route, 'clean narrative'))
clean_diff = re.search(r'a (\d+\.\d+)-pp increase', clean_text)
assert clean_diff, 'matched clean difference'
approx(clean_diff.group(1), control_value('PAMF', 'Permuted', 'clean', 'raw') -
       control_value('PAMF-Sup', 'Permuted', 'clean', 'raw'), 'clean PAMF versus supervised')

six_text = passage('Across the six simulated conditions, the supervised and complete PAMF identifiers')
six_values = re.findall(r'(\d+\.\d+)\\%', six_text)
six_claims = [('PAMF-Sup', 'Permuted', 'raw'), ('PAMF', 'Permuted', 'raw'),
              ('PAMF-Sup', 'Permuted', 'DURA-LU'), ('PAMF', 'Permuted', 'DURA-LU'),
              ('PAMF-PL', 'Natural', 'raw'), ('PAMF-PL', 'Natural', 'DURA-LU')]
assert len(six_values) == len(six_claims), six_values
for shown, (method, order, route) in zip(six_values, six_claims):
    approx(shown, control_value(method, order, 'six_practical_mean', route), (method, route, 'six narrative'))
six_diff = re.search(r'is (\d+\.\d+) pp lower', six_text)
gains = re.search(r'means by (\d+\.\d+) pp and (\d+\.\d+) pp', six_text)
assert six_diff and gains, 'six-condition matched differences'
sup_raw = control_value('PAMF-Sup', 'Permuted', 'six_practical_mean', 'raw')
full_raw = control_value('PAMF', 'Permuted', 'six_practical_mean', 'raw')
sup_dura = control_value('PAMF-Sup', 'Permuted', 'six_practical_mean', 'DURA-LU')
full_dura = control_value('PAMF', 'Permuted', 'six_practical_mean', 'DURA-LU')
approx(six_diff.group(1), sup_raw - full_raw, 'direct supervised versus PAMF')
approx(gains.group(1), sup_dura - sup_raw, 'supervised DURA gain')
approx(gains.group(2), full_dura - full_raw, 'PAMF DURA gain')

# Four stochastic channel/receiver simulations use one fixed model and cohort.
channel_files = [load_json('supplement_channel_02_03.json'), load_json('supplement_channel_04_05.json')]
assert all(f['status'] == 'ANALYZED' and f['sample_per_task'] == 3072 for f in channel_files)
assert len({f['model_seed'] for f in channel_files}) == 1
channel_rows = [r for f in channel_files for r in f['rows'] if r['task'] == 'cross_rx']
seeds = sorted({r['channel_seed'] for r in channel_rows})
assert len(seeds) == 4
direct = [one(channel_rows, channel_seed=s, route='raw')['six_accuracy_pct'] for s in seeds]
restored = [one(channel_rows, channel_seed=s, route='dura')['six_accuracy_pct'] for s in seeds]
stress = passage('A separate stress experiment')
channel_match = re.search(r'accuracy changes from (\d+\.\d+)\\% to (\d+\.\d+)\\% after restoration\. The four paired gains average (\d+\.\d+) pp', stress)
assert channel_match, 'four-channel comparison'
approx(channel_match.group(1), mean(direct), 'four-channel direct mean')
approx(channel_match.group(2), mean(restored), 'four-channel restored mean')
approx(channel_match.group(3), mean(y - x for x, y in zip(direct, restored)), 'four-channel paired gain')

print(f'PASS: {CHECKS} supplement checks matched source results and declared experimental roles')
