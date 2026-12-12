"""Offline paired summaries of independently scored, matched S0Q0 artifacts."""
import argparse
import csv
from pathlib import Path
from statistics import mean

from .io import read, require, write
from .scalr_pilot import CONFIG, CONSTRAINED, expected, _keys


def _csv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def _macro(values):
    return None if not values else mean(values)


def _row(rx, row, name):
    m = row['metrics']
    previous = {0: 0, 5: 0, 10: 5, 20: 10}[row['new_count']]
    rec = m['class_recall']
    old = m['old_macro_accuracy']
    restricted = row.get('old_restricted_macro')
    return dict(rx=rx, k=row['k'], n=row['new_count'], arm=name, query=m['count'],
                old=old, new=m['new_macro_accuracy'], H=m['H_macro'],
                F1=m['macro_f1'], floor=m['class_floor'], restricted=restricted,
                displacement=restricted-old if restricted is not None else None,
                past_new=_macro(rec[6:6+previous]), added=_macro(rec[6+previous:]))


def analyze(folder, out, previous=None):
    cfg = read(CONSTRAINED if previous else CONFIG)
    primary_arm = 'bounded_protected' if previous else 'protected'
    closure = read(folder / 'new/predictions_complete.json')
    require(closure['status'] == 'ALL_PREDICTIONS_FIXED' and not closure['G_loaded']
            and closure['G_calls'] == 0 and not closure['query_fit'], 'Expected frozen raw pilot')
    rows, detail, resources = [], [], []
    for rx in cfg['receivers']:
        current = folder / 'new' / rx
        reference = (previous or folder) / 'old' / rx
        def scores(path):
            complete = read(path / 'scores/complete.json')
            data = read(path / 'scores/metrics.json')
            require(complete['status'] == 'SCORED_COMPLETE' and data['truth_last']
                    and not data['target_feedback'] and data['model_seed'] == cfg['seed']
                    and data['capsule_id'].endswith(':' + cfg['episode'].replace('/', ':') + ':' + rx),
                    'Unscored or mismatched receiver')
            return data
        fresh, old = scores(current), scores(reference)
        require(fresh['capsule_id'] == old['capsule_id'] and _keys(fresh['rows']) == expected(cfg, rx)
                and len(fresh['rows']) == len(expected(cfg, rx)), 'Incomplete paired pilot')
        selected = [(r, r['arm']) for r in fresh['rows']]
        baseline = fresh
        if previous:
            baseline = scores(previous / 'new' / rx)
            require(baseline['capsule_id'] == fresh['capsule_id']
                    and _keys(baseline['rows']) == expected(read(CONFIG), rx), 'Wrong r02 comparison')
            for r in fresh['rows']:
                paired = [p for p in baseline['rows'] if p['arm'] == 'joint'
                          and p['split_id'] == r['split_id']]
                require(len(paired) == 1 and paired[0]['registered_classes'] == r['registered_classes']
                        and paired[0]['metrics']['class_counts'] == r['metrics']['class_counts'],
                        'C session differs between candidates')
            selected.extend((r, r['arm']) for r in baseline['rows'] if r['k'] == 5)
        for item in baseline['rows']:
            if item['k'] not in cfg['shots']:
                continue
            if item['arm'] != 'joint':
                continue
            for arm in (['R42', 'A0'] if not item['new_count'] else ['R42']):
                matches = [r for r in old['rows'] if r['split_id'] == item['split_id'] and
                           ((arm == 'A0' and r['stage'] == 'A0' and r['input_path'] == 'Q0') or
                            (arm == 'R42' and r['arm'] == 'R42' and r['stage'] == item['stage']
                             and r['input_path'] == 'S0Q0'))]
                require(len(matches) == 1, 'Missing unique archive control')
                r = matches[0]
                require(all(r[key] == item[key] for key in ('k', 'new_count', 'registered_classes'))
                        and r['metrics']['class_counts'] == item['metrics']['class_counts'],
                        'Archived split, class mapping or physical count differs')
                selected.append((r, arm))
        for r, arm in selected:
            row = _row(rx, r, arm)
            rows.append(row)
            header = {key: row[key] for key in ('rx', 'k', 'n', 'arm')}
            keys = ['class', 'day', 'scene']
            for i, name in enumerate(r['registered_classes']):
                detail.append(dict(header, axis=keys[0], group=name, count=r['metrics']['class_counts'][i],
                                   recall_or_macro=r['metrics']['class_recall'][i]))
            for axis in keys[1:]:
                for group, value in r['by_' + axis].items():
                    detail.append(dict(header, axis=axis, group=group, count=value['count'],
                                       recall_or_macro=value['macro_accuracy']))
        for entry in read(current / 'predictions/fits.json'):
            resources.append(dict(rx=rx, k=entry['k'], n=entry['n'], added=entry['new_physical_rows'],
                                  seconds=entry['fit_seconds'], extraction_s=entry['feature_seconds'],
                                  array_bytes=entry['state_bytes'], prior_mass=entry['audit']['old_head_mass'],
                                  **{key: entry['audit'].get(key) for key in
                                     ('step', 'old_before', 'old_proposed', 'old_final', 'old_limit')}))
    lookup = {(r['rx'], r['k'], r['n'], r['arm']): r for r in rows}
    for r in rows:
        b_arm = 'joint' if r['arm'] in ('protected','bounded_protected','bounded','balanced') else r['arm']
        b = lookup[r['rx'], r['k'], 0, b_arm]['old']
        r['B_to_C_drop'] = b - r['old'] if r['n'] else None
        r['internal_drop'] = b - r['restricted'] if r['n'] and r['restricted'] is not None else None
        if r['arm'] in ('protected', 'bounded_protected'):
            other = lookup[r['rx'], r['k'], r['n'], 'joint' if r['arm'] == 'protected' else 'bounded']
            require(abs(r['internal_drop']) < 1e-10 and abs(other['new'] - r['new']) < 1e-10,
                    'Old-rank or competition invariant failed')
    summary = []
    for k, n, arm in sorted({(r['k'], r['n'], r['arm']) for r in rows}):
        cells = [lookup[rx, k, n, arm] for rx in cfg['receivers']]
        item = dict(k=k, n=n, arm=arm)
        for key in list(rows[0])[5:]:
            values = [cell[key] for cell in cells]
            item[key] = mean(values) if None not in values else None
        summary.append(item)
    primary = []
    for rx in cfg['receivers']:
        def diff(n, field):
            return 100 * (lookup[rx, 5, n, primary_arm if n else 'joint'][field]
                          - lookup[rx, 5, n, 'R42'][field])
        primary.append(dict(rx=rx, H_pp=diff(20, 'H'), B_pp=diff(0, 'old'),
                            old_pp=diff(20, 'old'), new_pp=diff(20, 'new')))
    delta = {key: mean(p[key] for p in primary) for key in ('H_pp', 'B_pp', 'old_pp', 'new_pp')}
    positive = (delta['H_pp'] >= 1 and all(p['H_pp'] >= 0 for p in primary)
                and min(delta[key] for key in ('B_pp', 'old_pp', 'new_pp')) >= -1)
    out.mkdir(exist_ok=False)
    for name, values in [('paired', rows), ('summary', summary), ('breakdown', detail), ('cost', resources)]:
        _csv(out / (name + '.csv'), values)
    result = dict(run=cfg['run_id'], reference=cfg['parent'], input='S0Q0', primary=primary,
                  mean_delta_pp=delta, positive=positive, predictions=closure)
    write(out / 'verdict.json', result)
    print(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--previous', type=Path, help='For r03, the directory holding r02 and R42 scores')
    args = parser.parse_args()
    analyze(args.folder, args.out, args.previous)
