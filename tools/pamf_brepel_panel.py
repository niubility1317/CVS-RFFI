"""Build a self-contained comparison from frozen, already scored aggregate files."""
import argparse
from pamf_brepel_effects import calculate
from pamf_brepel_transfer import change_table, collect_ground, error_routes, native_summary, screening_table
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
SCENES = ['clean','practical_high','practical_mid','practical_low_suburban','practical_high_urban',
          'practical_mid_urban','practical_low_urban','six']
LEGACY = [305,306,307,102]
PHASE1 = {108:'20270101-phase1-pamf-brepel-pown-wisig-m8-r108',128:'20270102-phase1-pamf-balanced-roster-wisig-m8-r128',142:'20270102-phase1-pamf-boundary-profile-wisig-m8-r142',
          152:'20270102-phase1-pamf-joint-screen-wisig-m8-r152'}
CROSS = {138:306,139:102}
GROUPS = ['同源对照','双模型分工','边界与身份','换库与分类保护','身份筛选与权重','同包登记与移出']


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path,data):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        table=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        table.writeheader()
        table.writerows(data)


def numeric(row):
    result={}
    for key,v in row.items():
        if key in {'tx','role','arm','scope','key','method','scene','model','kind','id'}:
            result[key]=v
        elif v in ('','None'):
            result[key]=None
        else:
            result[key]=int(v) if v.isdigit() else float(v)
    return result


def get_data(reports,only_controls=False):
    ids=LEGACY+[138,139]
    if not only_controls:
        ids+=list(range(110,126))+list(range(130,138))+list(range(144,152))+list(range(154,162))
    def history(kind):
        return [r for r in rows(DOCS/f'PAMF_REAL_{kind}_20270101.csv') if int(r['run']) in LEGACY]
    def path(n):
        if n >= 300:
            return ROOT/'automation_reports/CV-SincNet'/f'20261231-phase2-osr-pown54-wisig-s2026092701-r{n}'/'results'
        prefix='20270101' if n<130 else '20270102'
        return ROOT/'automation_reports/CV-SincNet'/f'{prefix}-phase2-pamf-radio-open-wisig-s2026092701-r{n}'/'results'
    def merged(old,new):
        return [numeric(x)for x in history(old)+[q for i in ids[4:]for q in rows(path(i)/new)]]
    stats=merged('SUMMARY','summary.csv')
    tx=merged('RADIOS','real_unknown.csv')
    stage=merged('CONDITIONS','by_condition.csv')
    diff=merged('CHANGE','changes.csv')
    p1={k:rows(reports/v/'results/phase1_seven.csv')for k,v in PHASE1.items()} if not only_controls else {}
    base=history('PHASE1')
    result=[]
    protection=[]
    closed=[]
    arms=('R148','R120')
    for run in ids:
        group=0 if run in LEGACY else 1 if run in CROSS else 2 if run<130 else 3 if run<138 else 4 if run<154 else 5
        if group<=1:
            origin=CROSS.get(run,run)
            targets={x['scene']:(float(x['accuracy']),float(x['f1'])) for x in base if int(x['run'])==origin}
            title={305:'PAMF E50',306:'pOwn54',307:'pOwn54 · 1%',102:'brepel',
                   138:'pOwn54 → brepel',139:'brepel → pOwn54'}[run]
        else:
            cfg=json.loads((ROOT/f'configs/osr_pamf_rx_{run}.json').read_text(encoding='utf-8-sig'))
            name=cfg['ground']
            ref={2:108,3:128,4:142,5:152}[group]
            assert cfg['ground_row']==PHASE1[ref]+'/'+name+'_e75'
            targets={x['scene']:(float(x['target_acc']),float(x['target_macro_f1']))
                     for x in p1[ref] if x['model']==name}
            title=name+(' · 1%' if cfg['open_fraction'] else '')
        assert set(targets)==set(SCENES) and abs(targets['six'][0]-mean(targets[s][0] for s in SCENES[1:7]))<1e-7
        for scene in SCENES:
            closed.append(dict(run=run,model=title,scene=scene,accuracy=targets[scene][0],macro_F1=targets[scene][1]))
        # The independent scorer already computed the tied-score envelope. No threshold is selected here.
        original=json.loads((path(run)/'metrics.json').read_text(encoding='utf-8-sig'))
        bounds={(x['arm'],x['n']):x for x in original if x['subset']=='all'}
        for arm in arms:
            stat,=[x for x in stats if x['run']==run and x['arm']==arm]
            radios=[x for x in tx if x['run']==run and x['arm']==arm]
            gates=[x for x in stage if x['run']==run and x['arm']==arm and x['scope']=='all']
            assert sorted(q['n'] for q in gates)==[6,8,11,16,26]
            for item in gates:
                saved=bounds[('held_utility' if arm=='R148' else 'anchor_lr',item['n'])]
                assert all(abs(item[k]-saved[k]*100)<1.e-7 for k in ('A','R','B','C','loss','FR'))
                item['rank_ceiling']=100*saved['upper_R']
                protection.append(dict(run=run,method=title,arm=arm,n=item['n'],
                                       **{k:item[k] for k in ('known','unknown','B','C','A','R','W','FR','loss','rank_ceiling')}))
            assert len(radios)==len(set(x['tx']for x in radios))==30 and all(x['rejected']+x['false']==48 for x in radios)
            assert sum(x['false']for x in radios)==stat['false'] and stat['rejected']+stat['false']==1440
            assert stat['good']+stat['wrong']+stat['denied']==288
            assert abs(mean(x['H'] for x in gates)-stat['mean_H'])<1e-8
            assert abs(stat['R']-stat['rejected']/14.4)<1e-8 and abs(stat['A']-stat['good']/2.88)<1e-8
            result.append(dict(**stat,id=title,kind=GROUPS[group],networks=2 if group==1 else 1,
                               clean=targets['clean'][0],six=targets['six'][0],lowUrban=targets[SCENES[-2]][0]))
    ref={s['scene']:s['accuracy']for s in closed if s['run']==306}
    for row in result:
        a=next(x for x in result if x['run']==306 and x['arm']==row['arm'])
        for k in ['clean','six','R','A','H','mean_H','wrong','denied','false']:
            row['delta_'+k]=row[k]-a[k]
        row['worst_drop']=min(x['accuracy']-ref[x['scene']] for x in closed if x['run']==row['run'] and x['scene'] in SCENES[1:7])
        row['retained']=row['delta_clean']>=-.3000001 and row['delta_six']>=-.3000001 and row['worst_drop']>=-1.0000001
        row['joint']=row['retained'] and row['false']<a['false'] and row['good']>=a['good'] and row['denied']<=a['denied']
    effects=[]
    for q in diff:
        if q['run'] in ids and q['baseline']in ids and q['arm']in arms:
            effects.append(q)
    assert len(result)==len(ids)*2
    for item in stage:
        item.setdefault('rank_ceiling',None)
    return dict(protection=protection,summary=result,devices=tx,closed=closed,stages=stage,paired=effects,groups=GROUPS,scenes=SCENES)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--reports',type=Path,required=True,help='Phase1 automation_reports/CV-SincNet')
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--controls-only',action='store_true')
    a=p.parse_args()
    data=get_data(a.reports,a.controls_only)
    a.dest.mkdir(parents=True,exist_ok=True)
    write_csv(a.dest/'effects.csv',calculate(data['summary'],not a.controls_only))
    for name in ('summary','devices','closed','stages','paired','protection'):
        write_csv(a.dest/(name+'.csv'),data[name])
    write_csv(a.dest/'error_routes.csv',list(error_routes(data['summary'],data['devices'])))
    if not a.controls_only:
        data['source']=collect_ground({k:rows(a.reports/v/'results/fixed_comparison.csv') for k,v in PHASE1.items()})
        transfer=native_summary(data['summary'],data['source'])
        data['screening']=screening_table(transfer,{n:rows(a.reports/PHASE1[n]/'results/negative_exposure.csv')
                                                     for n in (142,152)})
        write_csv(a.dest/'screening.csv',data['screening'])
        write_csv(a.dest/'transfer.csv',list(transfer.values()))
        write_csv(a.dest/'contrasts.csv',list(change_table(transfer)))
    data['paired']=[q for q in data['paired']if q['n'] in (0,6) and q['key'] in ('A','R','H')]
    page=Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    blob=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('</','<\\/')
    (a.dest/'index.html').write_text(page.replace('__DATA__',blob),encoding='utf8')
    print('rows',len(data['summary']),'TX',len(data['devices']),'stage cells',len(data['stages']))
    print('joint results',[(x['run'],x['id'],round(x['R'],2),round(x['A'],2))for x in data['summary'] if x['arm']=='R148' and x['joint']])


if __name__=='__main__':
    main()
