"""Compare archived and independently scored outputs on the same physical splits."""
from pathlib import Path
import argparse
from statistics import mean

from .io import read, require, write
from .scalr_readout import _row, _csv
from .scalr_orbit_pilot import CONFIG, MARGIN, expected, pilot
from .scalr_complement_pilot import CONFIG as COMPLEMENT, ONESHOT


def load_scores(path, cfg, rx):
    done = read(path / 'scores/complete.json')
    data = read(path / 'scores/metrics.json')
    require(done['status'] == 'SCORED_COMPLETE' and data['truth_last'] and not data['target_feedback']
            and data['model_seed'] == cfg['seed']
            and data['capsule_id'].endswith(':' + cfg['episode'].replace('/', ':') + ':' + rx),
            'Unscored or mismatched receiver')
    return data


def report(folder, archive, out, config):
    cfg = read(config)
    closure = read(folder / 'new/predictions_complete.json')
    require(closure['status'] == 'ALL_PREDICTIONS_FIXED' and not closure['G_loaded']
            and closure['G_calls'] == 0 and not closure['query_fit'], 'Expected raw-only predictions')
    data, details, costs, weights = [], [], [], []
    for rx in cfg['receivers']:
        path = folder / 'new' / rx
        result = load_scores(path, cfg, rx)
        baseline = load_scores(archive / 'old' / rx, cfg, rx)
        require(result['capsule_id'] == baseline['capsule_id'] and
                len(result['rows']) == len(expected(cfg, rx)) and
                pilot._keys(result['rows']) == expected(cfg, rx), 'Missing or inconsistent scores')
        refs = {}
        for r in baseline['rows']:
            if r['arm'] == 'R42' and r['input_path'] == 'S0Q0':
                refs[r['split_id'], 'R42'] = r
            elif r['stage'] == 'A0' and r['input_path'] == 'Q0':
                refs[r['split_id'], 'A0'] = r
        chosen = {}
        for r in result['rows']:
            sid = r['split_id']
            chosen[sid, r['arm']] = r
            for arm in (['R42', 'A0'] if r['stage'] == 'B' else ['R42']):
                original = refs[sid, arm]
                require(all(r[k] == original[k] for k in ('registered_classes', 'new_count', 'k'))
                        and original['metrics']['class_counts'] == r['metrics']['class_counts'],
                        'Archive class, count or split mismatch')
                chosen[sid, arm] = original
        for (sid, arm), r in chosen.items():
            row = _row(rx, r, arm)
            m = r['metrics']
            # Cross-group errors as class macro rates; leave role attribution on the score side.
            cm = m['confusion']
            row['old_to_new'] = mean(sum(a[6:])/sum(a) for a in cm[:6]) if len(cm)>6 else None
            row['new_to_old'] = mean(sum(a[:6])/sum(a) for a in cm[6:]) if len(cm)>6 else None
            data.append(row)
            head = {key: row[key] for key in ('rx', 'k', 'n', 'arm')}
            for i, name in enumerate(r['registered_classes']):
                details.append(dict(head, axis='class', key=name, count=m['class_counts'][i],
                                    recall_or_macro=m['class_recall'][i]))
            for axis in ('day','scene'):
                for group, stats in r['by_' + axis].items():
                    details.append(dict(head, axis=axis, key=group, count=stats['count'],
                                        recall_or_macro=stats['macro_accuracy']))
        for fit in read(path / 'predictions/fits.json'):
            row = dict(rx=rx, k=fit['k'], n=fit['n'], added=fit['added'],
                       labels=fit['physical_rows'], extraction_s=fit['feature_seconds'],
                       fit_s=fit['fit_seconds'], array_bytes=fit['state_bytes'])
            costs.append(row)
            if config == MARGIN:
                for arm, meta in fit['reference'].items():
                    require(meta['iterations'] > 0 and meta['objective_final'] <= meta['objective_start']
                            and not meta['query_fit'], 'Invalid convergence record')
                    weights.append(dict(rx=rx, k=fit['k'], n=fit['n'], arm=arm, **meta))
            elif config == ONESHOT:
                weights.append(dict(rx=rx, k=fit['k'], n=fit['n'], **fit['reference']))
            elif config == COMPLEMENT and fit['k'] > 1:
                meta = fit['reference']
                for key, risk in zip(('membership', 'utility') if fit['n'] else ('B',),
                                     meta['risk'] or [None], strict=True):
                    weights.append(dict(rx=rx, k=fit['k'], n=fit['n'], arm=key,
                        **meta['residual_weights'], scale=risk['scale'] if risk else None,
                        gap=risk['weight'][0] if risk else None,
                        margin=risk['weight'][1] if risk else None,
                        bias=risk['weight'][2] if risk else None,
                        old_used=risk['informative'][0] if risk else None,
                        new_used=risk['informative'][1] if risk else None))
            elif fit['calibration']:
                for name, cal in zip(('calibration_only','full_mean','full'), fit['calibration'], strict=True):
                    weights.append(dict(rx=rx, k=fit['k'], n=fit['n'], arm=name,
                         old_pair_mass=sum(cal['old'][16:]), new_pair_mass=sum(cal['new'][16:]) if fit['n'] else None,
                         boundary_pair_coefficient=sum(cal['boundary'][16:-1]) if fit['n'] else None,
                         intercept=cal['boundary'][-1] if fit['n'] else None, scale=cal['scale']))
    lookup = {(r['rx'],r['k'],r['n'],r['arm']):r for r in data}
    for r in data:
        arm = r['arm']
        if config == COMPLEMENT and arm in ('membership','utility','full'):
            arm = 'stack' if arm == 'full' else 'reference'
            require(abs(r['restricted'] - lookup[r['rx'],r['k'],r['n'],arm]['restricted']) < 1e-10,
                    'Group adjustment altered the old-only winner')
        elif arm in ('retain_all','retain_relative'):
            arm = 'ce'
        elif arm == 'within':
            arm = 'full'
        elif arm == 'boundary':
            arm = 'reference'
        before = lookup[r['rx'],r['k'],0,arm]['old']
        r['B_to_C_drop'] = before-r['old'] if r['n'] else None
        r['internal_drop'] = before-r['restricted'] if r['n'] else None
        if r['n'] and r['arm'] in ('within','boundary'):
            shared = 'reference' if r['arm']=='within' else 'full'
            other = lookup[r['rx'],r['k'],r['n'],shared]
            require(all(abs(r[key]-other[key]) < 1e-10 for key in ('old_to_new','new_to_old')),
                    'Rank-only ablation changed group decisions')
    summary = []
    for k,n,arm in sorted({(r['k'],r['n'],r['arm']) for r in data}):
        cells = [lookup[rx,k,n,arm] for rx in cfg['receivers']]
        row = dict(k=k,n=n,arm=arm)
        for key in list(cells[0])[5:]:
            values = [cell[key] for cell in cells]
            row[key] = mean(values) if None not in values else None
        summary.append(row)
    primary = 'retain_relative' if config == MARGIN else 'full'
    baseline_b = {CONFIG:'full', MARGIN:'ce', COMPLEMENT:'stack', ONESHOT:'full'}[config]
    shot = 1 if config == ONESHOT else 5
    diffs = []
    for rx in cfg['receivers']:
        def delta(n, key):
            arm = primary if n else baseline_b
            return 100 * (lookup[rx,shot,n,arm][key] - lookup[rx,shot,n,'R42'][key])
        diffs.append(dict(rx=rx, B_pp=delta(0,'old'), H_pp=delta(20,'H'),
                         old_pp=delta(20,'old'), new_pp=delta(20,'new')))
    m = {key: mean(d[key] for d in diffs) for key in ('B_pp','H_pp','old_pp','new_pp')}
    ok = (m['H_pp'] >= 1 and min(d['H_pp'] for d in diffs)>=0
          and min(m[key] for key in ('B_pp','old_pp','new_pp'))>=-1)
    out.mkdir(exist_ok=False)
    for file, rows in [('paired',data),('summary',summary),('breakdown',details),('cost',costs),
                       ('optimization' if config == MARGIN else 'calibration',weights)]:
        _csv(out / (file+'.csv'), rows)
    write(out / 'verdict.json', dict(run=cfg['run_id'], baseline=cfg['parent'], primary=primary,
          per_receiver=diffs, mean_delta_pp=m, positive=ok, prediction_closure=closure))
    print(primary,m,ok,diffs)
    for r in summary:
        if r['n'] in (0,20):
            print(r['k'],r['n'],r['arm'],*[round(r[key]*100,3) if r[key] is not None else '-'
                  for key in ('old','new','H','F1','floor','old_to_new','new_to_old')])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('folder','archive','out'):
        parser.add_argument(name,type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--margin', action='store_const', dest='config', const=MARGIN)
    group.add_argument('--complement', action='store_const', dest='config', const=COMPLEMENT)
    group.add_argument('--oneshot', action='store_const', dest='config', const=ONESHOT)
    args = parser.parse_args()
    report(args.folder, args.archive, args.out, args.config or CONFIG)
