"""Compare native enrollment, conditional absence and mixed galleries on Phase1 V only.

All selection inputs come from source-only aggregate tables. There is no query,
target score, downlink reader or trainable parameter in this analysis.
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
SCENES = ('practical_high','practical_mid','practical_low_suburban',
          'practical_high_urban','practical_mid_urban','practical_low_urban')
ROLES = ('real','proxy','proxy_same_parent')
CATEGORIES = ('replacement','distractor','low','high','switch')


def table(folder, name):
    with (folder / (name+'.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(folder, name, data):
    with (folder / (name+'.csv')).open('w', encoding='utf-8-sig', newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator='\n')
        out.writeheader()
        out.writerows(data)


def six(rows, key):
    assert len(rows)==6 and {x['scene'] for x in rows}==set(SCENES)
    return mean(float(x[key]) for x in rows)


def extract(reports, run):
    config = json.loads((ROOT/f'configs/pamf_transfer_{run}.json').read_text(encoding='utf-8-sig'))
    root = reports / config['run_id'] / 'results'
    member = table(root,'native_member_scores_switches')
    gallery = table(root,'native_member_scores')
    held = table(root,'both_readouts')
    extra = table(root,'virtual_both')
    for name in config['rows']:
        s = [x for x in held if x['version']==name and x['readout']=='native']
        values = {x['scene']:x for x in s}
        assert set(values)=={'clean','six',*SCENES} and len(s)==8
        y = dict(run=run,model=name.removesuffix('_e75'),clean_S=float(values['clean']['S']))
        for key in ('S','A','R','loss','auc','oscr','below','overlap','scatter','effective_rank','threshold'):
            y[key]=float(values['six'][key])
        selected = [x for x in extra if x['version']==name and x['phase']=='after' and x['readout']=='native']
        assert len(selected)==3 and len({x['seed'] for x in selected})==3
        for key in ('A','R','auc','oscr','sibling_rank'):
            y['analytic_'+key]=mean(float(x[key]) for x in selected)
        for ref in ('same','clean'):
            for role in ROLES:
                subset=[x for x in member if x['model']==name and x['query']==role
                        and x['scene'] in SCENES and x['reference']==ref]
                for row in subset:
                    assert abs(sum(float(row[k]) for k in CATEGORIES)-100)<1.e-7
                    assert float(row['switch'])<=min(float(row['A']),float(row['R']))+1.e-7
                for key in ('A','R','prefer','higher',*CATEGORIES):
                    y[f'{ref}_{role}_{key}']=six(subset,key)
            mixed=[x for x in gallery if x['model']==name and x['reference']==ref
                   and x['scene'] in SCENES and x['task']=='mixed']
            for key in ('A','R','auc','oscr','loss'):
                y[f'{ref}_mixed_{key}']=100*six(mixed,key)
        yield y


def judge(row, baseline):
    keys=('S','A','R','loss','same_real_switch','same_proxy_switch','same_proxy_same_parent_switch',
          'same_real_A','same_real_R','same_proxy_A','same_proxy_R','same_mixed_auc','same_mixed_oscr',
          'clean_real_switch','clean_proxy_switch','analytic_A','analytic_R','analytic_oscr')
    delta={k:row[k]-baseline[k] for k in keys}
    both=min(delta['same_real_switch'],delta['same_proxy_switch'])
    ok=both>=2-1.e-8 and delta['S']>=-.5-1.e-8 and delta['A']>=-1-1.e-8
    return dict(run=row['run'],model=row['model'],reference=baseline['model'],
                passes=ok,min_switch_gain=both,**{'delta_'+k:v for k,v in delta.items()})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reports',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--runs',type=int,nargs='+',required=True)
    args=p.parse_args()
    result=[row for n in args.runs for row in extract(args.reports,n)]
    by_name={x['model']:x for x in result}
    assert len(by_name)==len(result)
    checks=[]
    for row in result:
        if row['run']==152:
            continue
        name=row['model']
        if name.startswith(('tone','field')):
            parent=by_name['fieldFlip16' if name.startswith('field') else 'toneFlip16']
            checks.append(judge(row,parent))
    args.dest.mkdir(parents=True,exist_ok=True)
    write(args.dest,'source_summary',result)
    if checks:
        write(args.dest,'source_deltas',checks)
        passed=[x for x in checks if x['passes']]
        print('passing',[(x['model'],round(x['min_switch_gain'],3)) for x in passed])
        if passed:
            print('strongest minimum gain',max(passed,key=lambda x:x['min_switch_gain'])['model'])
    for z in result:
        print(z['model'],*[round(z[k],2) for k in
              ('S','A','R','same_real_switch','same_proxy_switch','same_proxy_same_parent_switch',
               'same_mixed_auc','analytic_oscr')])


if __name__=='__main__':
    main()
