"""Rebuild summary graphics from frozen, aggregate score tables. No query-side inputs."""
from pathlib import Path
import csv,json
from statistics import mean
from collections import defaultdict
project=Path(__file__).resolve().parents[1]
reports=project/'automation_reports/CV-SincNet'
root=reports/'20261230-phase2-scalr-cross-originals-wisig-s2026092702-r118'
gates=reports/'20261230-phase2-scalr-robust-handoff-wisig-s2026092701-r138'
target=project/'docs'/'SCALR_PAGR_OSR_20261230'
def records(name,folder=root):
    with (folder/(name+'.csv')).open(encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)
def H(a,b):return 2*a*b/(a+b)
def omission(folder=root,names=('originals','raw','orig_direct','prefix_evidence','spectral_domain')):
    rows={}
    old=set()
    for r in records('results/devices',folder):
        if r['classes']=='6':old.add(r['tx'])
        if r['classes']=='26' and r['arm'] in names:
            rows.setdefault((r['pool'],r['rx'],r['arm']),{})[r['tx']]=float(r['recall'])
    all_names=set(next(iter(rows.values())))
    units=sorted({(p,rx) for p,rx,_ in rows})
    assert len(old)==6 and len(all_names)==26 and len(units)==10
    assert all(set(r)==all_names for r in rows.values())
    def performance(arm,drop):
        v=[]
        for p,x in units:
            d=rows[p,x,arm]
            a=mean(t for k,t in d.items() if k in old and k!=drop)
            b=mean(t for k,t in d.items() if k not in old and k!=drop)
            v.append([a,b,H(a,b)])
        return [mean(k) for k in zip(*v)]
    for tag in names[1:]:
        for drop in [None,*sorted(all_names)]:
            u,v=performance(names[0],drop),performance(tag,drop)
            yield dict(reference=tag,removed=('initial' if drop in old else 'new') if drop else 'none',
                       removed_name=drop or '',old=u[0]-v[0],new=u[1]-v[1],H=u[2]-v[2])
def strata():
    box=defaultdict(list)
    for r in records('results/slices'):
        if r['classes']=='26' and r['arm'] in ('raw','prefix_evidence','orig_direct','originals'):
            box[(r['axis'],r['value'],r['arm'])].append(r)
    for axis,value in sorted({(a,v) for a,v,_ in box}):
        for key in ['raw','orig_direct','prefix_evidence']:
            rows=box[axis,value,'originals']
            prev=box[axis,value,key]
            assert len(rows)==len(prev)==10
            assert [(x['pool'],x['rx'],x['count']) for x in rows]==[(x['pool'],x['rx'],x['count']) for x in prev]
            def metric(z):
                return mean(float(x[z])-float(y[z]) for x,y in zip(rows,prev))
            yield dict(axis=axis,value=value,reference=key,count=sum(int(v['count']) for v in rows),
                       old=metric('old'),new=metric('new'),H=metric('H'),f1=metric('f1'),
                       net=sum(int(a['correct'])-int(b['correct']) for a,b in zip(rows,prev)))

SCENES=['郊区高仰角','郊区中仰角','郊区低仰角','城区高仰角','城区中仰角','城区低仰角']
DAYS=['03/01','03/08','03/15','03/23']
CLOSED=dict(raw='R88 直通',pagr='R88 恢复 PAMF',dual='R97 双路',anchor='R99 原六类供体',
            transfer='R99 全部供体',memory='R104 历史复核',guarded='R107 同条支持',
            background='R109 异类参照',spectral_domain='R112 局部白化',
            prefix_evidence='R114 前缀核验',orig_direct='R117 同法直通',orig_inside='R117 仅组内',
            originals='R117 双路')
OSR=dict(raw='R88 原判定',orig_direct='R117 直通提名',originals='R117 双路提名',
         route_agreement='R116 共识提名',route_selective='R116 分歧加验',
         route_strict='R116 严格双名',hold_direct='保留接收，R117 直通换名',
         hold_consensus='R122 保持接收后换名',hold_paired='保留接收，R117 双路换名',
         hold_dominant='R138 保持接收后换名',strict_dominant='R138 严格双名')


def data_rows(file,fields,arms):
    with file.open(encoding='utf-8-sig') as src:
        for row in csv.DictReader(src):
            if row['arm'] in arms:
                yield {k:row[k] if k in ('arm','pool','rx','verifier','tx','axis','value','group','control','panel') else
                       float(row[k]) if row[k] else None for k in fields.split()}


def dump(suffix,rows):
    with target.with_name(target.name+suffix).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


BUDGET={
    'pilot':'20261230-phase2-scalr-pooled-budget-wisig-s2026092701-r120',
    'cross':'20261230-phase2-scalr-cross-budget-wisig-s2026092702-r121',
}
BUDGET_ARMS={'pooled':'R120 双路','pooled_direct':'R120 同法直通','raw':'R88 直通',
             'pagr':'R88 恢复 PAMF','blocks':'各块独立后平均','initial':'仅原六类估计末级统计','R42':'R42'}
SHOTS=(1,5,10,20)
STAGES=(6,8,11,16,26)


def budgets(folder,units):
    """Check natural row counts, common-panel identity counts and old loss accounting."""
    rows=list(data_rows(folder/'results/summary.csv',
            'panel k classes arm units count correct old new H f1 batch history loss B internal displacement',BUDGET_ARMS))
    lookup={(r['panel'],r['k'],r['classes'],r['arm']):r for r in rows}
    if len(lookup)!=len(rows) or len(rows)!=len(SHOTS)*2*len(STAGES)*len(BUDGET_ARMS):
        raise ValueError('Incomplete support matrix')
    for shot in SHOTS:
        for n in STAGES:
            common=lookup['common',1,n,'pooled']['count']
            natural=lookup['natural',shot,n,'pooled']['count']
            if common>natural or natural<=0:
                raise ValueError('Invalid query counts')
            for arm in BUDGET_ARMS:
                for mode,size in [('common',common),('natural',natural)]:
                    r=lookup[mode,shot,n,arm]
                    if (r['units']!=units or r['count']!=size or not 0<=r['correct']<=size
                        or abs(r['loss']-r['internal']-r['displacement'])>1.e-7):
                        raise ValueError('Inconsistent support panel')
    checks=[]
    with (folder/'checks.csv').open(encoding='utf-8-sig') as f:
        values=[x for x in csv.DictReader(f) if x['arm']=='pooled']
    for k in SHOTS:
        part=[x for x in values if int(x['k'])==k]
        if len(set((r['pool'],r['rx']) for r in part))!=units or len(part)!=units:
            raise ValueError('Missing retention checks')
        checks.append(dict(k=k,units=units,stable=sum(r['stable']=='True' for r in part),
                           under5=sum(r['under5']=='True' for r in part),
                           old=min(float(r['initial_min']) for r in part),
                           history=min(float(r['history_min']) for r in part)))
    return dict(rows=rows,checks=checks)


COLD_ARMS={'contrast':'直通方向保护','cold_direct':'R133 同法直通','cold_paired':'R133 双路',
           'cold_equal':'R133 新旧组等权','risk_direct':'R134 同法直通','risk_prior':'R134 只恢复旧头',
           'risk_features':'R134 只增加新类恢复特征','risk_paired':'R134 双路',
           'risk_strict':'R134 固定对数门槛','risk_tail':'R134 异类尾部门槛',
           'rank_direct':'R140 同法直通','rank_prior':'R140 只恢复旧头与参照',
           'rank_features':'R140 只增加新类恢复特征','rank_paired':'R140 双路秩校准',
           'rank_positive':'R140 只上调旧类','rank_strict':'R140 严格边界'}


def cold_start():
    root=reports/'20261230-phase2-scalr-response-rank-wisig-s2026092701-r140'
    fields='arm classes units count correct old new H f1 loss B old_only new_only internal displacement history batch'
    rows=list(data_rows(root/'results/summary.csv',fields,COLD_ARMS))
    table={(r['classes'],r['arm']):r for r in rows}
    if len(rows)!=len(table) or len(rows)!=4*len(COLD_ARMS):
        raise ValueError('Missing C0 rows')
    for n in (6,11,16,26):
        for arm in COLD_ARMS:
            r=table[n,arm]
            if r['units']!=2 or abs(r['loss']-r['internal']-r['displacement'])>1.e-7:
                raise ValueError('Invalid C0 reference or loss')
        if n>6:
            for arm in ('risk_paired','risk_strict','risk_tail','rank_paired','rank_positive','rank_strict'):
                for k in ('new_only','old_only'):
                    if abs(table[n,arm][k]-table[n,'cold_paired'][k])>1.e-7:
                        raise ValueError('C0 calibration changed an internal choice')
    return rows


def replay_costs():
    folder=reports/'20261230-phase2-scalr-ready-budget-wisig-s2026092701-r132'/'results'
    info=json.loads((folder/'verdict.json').read_text(encoding='utf8'))
    if (info['status']!='SCORED' or info['packets']!=576 or
            any(info[k] for k in ('different','frozen_different','rank_changes','nonclose'))):
        raise ValueError('The R132 same-packet checks changed')
    with (folder/'summary.csv').open(encoding='utf-8-sig') as f:
        rows=[{k:float(v) for k,v in x.items()} for x in csv.DictReader(f) if int(x['classes'])==26]
    if sorted(r['k'] for r in rows)!=[5,10,20] or any(r['count']!=128 for r in rows):
        raise ValueError('Invalid 26-class benchmark')
    return sorted(rows,key=lambda r:r['k'])


ARRIVAL={
    'pilot':'20261230-phase2-scalr-arrival-budget-wisig-s2026092701-r136',
    'cross':'20261230-phase2-scalr-cross-arrival-budget-wisig-s2026092702-r137',
}
ARRIVAL_ARMS=dict(base='旧 5 新 5',new_more='旧 5 新 10 · 双路',new_direct='旧 5 新 10 · 同法直通',
                  raw='旧 5 新 10 · R88 直通',old_more='旧 10 新 5',both_more='旧 10 新 10 · 分块',
                  pooled='旧 10 新 10 · R120 联合',new_blocks='新类两块独立判名',
                  fixed_donor='仅补注册与早期识别',donor_only='仅补末级域估计')


def arrival_budget(folder,size):
    rows=list(data_rows(folder/'results/summary.csv',
        'arm classes units count correct old new H f1 loss B old_only new_only internal displacement history batch',
        ARRIVAL_ARMS))
    table={(r['classes'],r['arm']):r for r in rows}
    if len(rows)!=len(table) or len(rows)!=5*len(ARRIVAL_ARMS):
        raise ValueError('Missing arrival-budget comparisons')
    for n in STAGES:
        for arm in ARRIVAL_ARMS:
            r=table[n,arm]
            if (r['count']!=table[n,'base']['count'] or r['units']!=size or
                    abs(r['loss']-r['internal']-r['displacement'])>1.e-7):
                raise ValueError('Unpaired O5N10 cohorts or invalid loss')
    with (folder/'stability.csv').open(encoding='utf-8-sig') as f:
        z=[r for r in csv.DictReader(f) if r['arm']=='new_more']
    if len(z)!=size:
        raise ValueError('Missing stability checks')
    return dict(rows=rows,old5=sum(r['under5']=='True' for r in z),
                stable=sum(r['stable']=='True' for r in z),worst=max(float(r['loss']) for r in z))


ROUTES={'o5n5':('base','base_direct'),'o5n10':('new_more','new_direct'),
        'o10n5':('old_more','old_direct'),'o10n10':('both_more','both_direct'),
        'pooled':('pooled','pooled_direct'),'one_path':('pagr','raw')}
ROUTE_LABELS={'o5n5':'旧 5 新 5','o5n10':'旧 5 新 10','o10n5':'旧 10 新 5',
              'o10n10':'旧 10 新 10 · 分块','pooled':'旧 10 新 10 · R120 联合',
              'one_path':'旧 5 新 10 · R88 恢复替换直通'}


def pathway_differences(folder):
    """Within K10 queries, pair all methods before summarizing across pooled observations."""
    from itertools import product
    import numpy as np
    box=defaultdict(dict)
    arms={a for ab in ROUTES.values() for a in ab}
    for name in ['units','slices']:
        with (folder/'results'/(name+'.csv')).open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                a=r['arm']
                if r['classes']!='26' or a not in arms:
                    continue
                key=r.get('axis','all'),int(r.get('value',0)),a
                sample=r['rx'],r['pool']
                if sample in box[key]:
                    raise ValueError('Duplicate exposure row')
                box[key][sample]=r
    cells=sorted(box['all',0,'base'])
    receivers=sorted(set(rx for rx,_ in cells))
    order=list(product(range(5),repeat=5))
    if len(cells)!=10 or len(receivers)!=5:
        raise ValueError('Expected two pools for each receiver')
    if cells!=list(product(receivers,['P02','P03'])):
        raise ValueError('Cannot pair receiver clusters')
    interest={'all':['全部场景'],'scene':SCENES,'day':DAYS}
    for axis,values in interest.items():
        for j,label in enumerate(values):
            def data(arm,field):
                group=box[axis,j,arm]
                if set(group)!=set(cells):
                    raise ValueError('Missing matched observations')
                return np.array([float(group[s][field]) for s in cells])
            def inter(terms,q):
                return sum(w*data(arm,q) for arm,w in terms.items())
            tests={route:{a:1,b:-1} for route,(a,b) in ROUTES.items()}
            tests.update(new_support={'new_more':1,'base':-1},raw_gain={'new_more':1,'raw':-1},
                         interaction={'new_more':1,'new_direct':-1,'base':-1,'base_direct':1})
            for name,terms in tests.items():
                count=data('base','count')
                if any(not np.array_equal(data(k,'count'),count) for k in terms):
                    raise ValueError('Different exposure denominators')
                delta=inter(terms,'H')
                clusters=delta.reshape(5,2).mean(1)
                lo,hi=np.percentile(clusters[np.array(order)].mean(1),[2.5,97.5])
                yield dict(axis=axis,value=j,label=label,contrast=name,count=int(count.sum()),
                           H=float(delta.mean()),old=float(inter(terms,'old').mean()),
                           new=float(inter(terms,'new').mean()),F1=float(inter(terms,'f1').mean()),
                           low=float(lo),high=float(hi),positive=int((delta>1.e-9).sum()),
                           net=int(inter(terms,'correct').sum()))


def verify_pathways(data,arrival):
    ref={q['arm']:q for q in arrival['rows'] if q['classes']==26}
    for axis in ('scene','day'):
        for row in (r for r in data if r['axis']=='all'):
            slices=[q for q in data if q['axis']==axis and q['contrast']==row['contrast']]
            if any(sum(q[k] for q in slices)!=row[k] for k in ('count','net')):
                raise ValueError('A stratum lost paired changes')
            if row['contrast']=='o5n10':
                if abs(row['H']-ref['new_more']['H']+ref['new_direct']['H'])>1.e-7:
                    raise ValueError('Unpaired PAGR readout')


def live_times():
    folder=reports/'20261230-phase2-scalr-delayed-live-wisig-s2026092701-r139'
    with (folder/'results/batch_check.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    fields=('accept_changes','name_changes','accepted_name_changes')
    if len(rows)!=56 or sum(int(r['count']) for r in rows)!=96768 or any(int(r[t]) for r in rows for t in fields):
        raise ValueError('R139 physical packet verification changed')
    timing=json.loads((folder/'timing.json').read_text(encoding='utf8'))
    keys=['frontend','classify','verify','adjust','nominate','total']
    return [dict(n=int(n),p95=r['total']['p95_ms'],**{k:r[k]['p50_ms'] for k in keys})
            for n,r in sorted(timing.items(),key=lambda pair:int(pair[0]))]


MECHANISMS=[
    ('R142','20261230-phase2-scalr-joint-residual-wisig-s2026092701-r142',
     {'new_more':'R136 双路参照','joint_scatter':'只共享早期类内散布','joint_centers':'只共享早期中心',
      'joint_direct':'R142 直通','joint_paired':'R142 同时共享'},'joint_paired','joint_direct'),
    ('R144','20261230-phase2-scalr-balanced-slots-wisig-s2026092701-r144',
     {'new_more':'R136 双路参照','new_blocks':'两组独立判名后平均','slot_early':'只改早期六组',
      'slot_exact':'只改末级平均','slot_mean':'六组独立判名后平均','slot_direct':'R144 直通',
      'slot_paired':'R144 均衡六组与精确平均'},'slot_paired','slot_direct'),
    ('R146','20261230-phase2-scalr-anchored-rank-wisig-s2026092701-r146',
     {'new_more':'R136 双路参照','joint_paired':'R142 共享后全类竞争','keep_scatter':'只用散布重排',
      'keep_centers':'只用中心重排','keep_cohorts':'分开重排历史与本批','keep_both':'两组分别重排',
      'keep_direct':'R146 直通','keep_paired':'R146 保留旧组决定'},'keep_paired','keep_direct'),
]


def mechanism_tables(panels, specs):
    """All arms in one table must have the same physical budget and queries as the reference."""
    answer={}
    control={q['classes']:q for q in panels['rows'] if q['arm']=='new_more'}
    fields='arm classes units count correct old new H f1 loss old_only new_only internal displacement history batch'
    for version,run,names,method,direct in specs:
        folder=reports/run
        rows=list(data_rows(folder/'results/summary.csv', fields, names))
        data={(r['classes'],r['arm']):r for r in rows}
        if len(rows)!=len(data) or len(rows)!=len(STAGES)*len(names):
            raise ValueError('Incomplete mechanism table')
        for n,b in control.items():
            a=data[n,'new_more']
            for k in ('count','correct','old','new','H','loss'):
                if a[k]!=b[k] and abs(a[k]-b[k])>1.e-7:
                    raise ValueError('Different reference roster or readout')
            for arm in names:
                v=data[n,arm]
                if (v['count']!=a['count'] or v['units']!=a['units'] or
                        abs(v['loss']-v['internal']-v['displacement'])>1.e-7):
                    raise ValueError('Wrong method panel or old-loss measure')
        check=json.loads((folder/'decision.json').read_text(encoding='utf8'))
        delta=data[26,method]['H']-data[26,'new_more']['H']
        diff=data[26,method]['H']-data[26,direct]['H']
        if abs(check['H']-delta)>1.e-7 or abs(check['H_direct']-diff)>1.e-7:
            raise ValueError('Comparison does not reproduce preregistered endpoints')
        answer[version]=dict(names=names,method=method,direct=direct,rows=rows,run=run,
                             passed=check['passed'],worst=check['max_loss'])
    return answer


def build():
    omission_table=list(omission())
    slices=list(strata())
    for r in slices:
        r['label']=(DAYS if r['axis']=='day' else SCENES)[int(r['value'])]
    scores=list(data_rows(root/'results/summary.csv',
        'arm classes old new H f1 loss B old_only internal displacement history batch correct',CLOSED))
    closed={(r['arm'],r['classes']):r for r in scores}
    for r in omission_table:
        if r['removed']=='none':
            for m in ['old','new','H']:
                if abs(r[m]-closed['originals',26][m]+closed[r['reference'],26][m])>1.e-7:
                    raise ValueError('Recomputed identity means differ')
    for key in ('raw','prefix_evidence','orig_direct'):
        for axis in ('day','scene'):
            subset=[r for r in slices if r['reference']==key and r['axis']==axis]
            if (sum(r['count'] for r in subset)!=262664 or sum(r['net'] for r in subset)!=
                    closed['originals',26]['correct']-closed[key,26]['correct']):
                raise ValueError('Lost one or more physical packets')
    per=list(data_rows(root/'results/units.csv','arm classes pool rx old new H loss correct count',CLOSED))
    check=list(records('p0'))
    p0={k:sum(x['arm']==k and x['P0']=='True' for x in check) for k in CLOSED}
    dom=[]
    donors=list(records('donors'))
    for n in [11,16,26]:
        x=[r for r in donors if int(r['classes'])==n]
        if len(x)!=10:
            raise ValueError('Missing transfer pair')
        dom.append(dict(classes=n,**{field:mean(float(r[field]) for r in x)
                        for field in ('old','batch','bg_old','bg_batch','sd_old','sd_batch')}))
    open_rows=list(data_rows(gates/'results/summary.csv',
        'arm classes verifier known unknown true_accept false_accept wrong_accept A R AUROC OSCR A_at10',OSR))
    changes=[r for r in data_rows(gates/'results/changes.csv',
        'arm classes verifier control gain lost fa_added fa_removed changed_known changed_unknown renames',OSR)
        if r['control']=='raw']
    key=lambda q:(q['verifier'],q['classes'],q['arm'])
    open_table={key(q):q for q in open_rows}
    for d in changes:
        v,n,method=key(d)
        a,b=open_table[v,n,method],open_table[v,n,'raw']
        if a['true_accept']-b['true_accept']!=d['gain']-d['lost'] or a['false_accept']-b['false_accept']!=d['fa_added']-d['fa_removed']:
            raise ValueError('Inconsistent open-set counterfactual')
        if method.startswith('hold_') and (d['changed_known'] or d['changed_unknown']):
            raise ValueError('Membership moved')
        if v=='R220':
            z=open_table['R215',n,method]
            if any(abs(a[j]-z[j])>1.e-7 for j in ['true_accept','false_accept','wrong_accept','OSCR','AUROC']):
                raise ValueError('R220 is not an equivalent readout')
    if len(scores)!=4*len(CLOSED) or len(per)!=10*len(scores) or len(open_table)!=30*4*len(OSR) or len(changes)!=len(open_table):
        raise ValueError('Incomplete comparison data')
    budget={k:budgets(reports/v,2 if k=='pilot' else 10) for k,v in BUDGET.items()}
    arrival={k:arrival_budget(reports/v,2 if k=='pilot' else 10) for k,v in ARRIVAL.items()}
    pathways=list(pathway_differences(reports/ARRIVAL['cross']))
    verify_pathways(pathways,arrival['cross'])
    dump('_pathways.csv',pathways)
    dropped=list(omission(reports/ARRIVAL['cross'],('new_more','base','new_direct','raw','new_blocks')))
    combined={r['arm']:r for r in arrival['cross']['rows'] if r['classes']==26}
    for r in dropped:
        if r['removed']=='none' and any(abs(combined['new_more'][m]-combined[r['reference']][m]-r[m])>1.e-7
                                      for m in ('old','new','H')):
            raise ValueError('A pooled identity mean was lost')
    dump('_arrival_omissions.csv',dropped)
    mechanisms=mechanism_tables(arrival['pilot'],MECHANISMS)
    cross_specs=[('R147','20261230-phase2-scalr-cross-anchored-rank-wisig-s2026092702-r147',*MECHANISMS[2][2:])]
    mechanisms.update(mechanism_tables(arrival['cross'],cross_specs))
    payload=dict(mechanisms=mechanisms,arrival_omissions=dropped,pathways=pathways,route_labels=ROUTE_LABELS,arrival=arrival,arrival_arms=ARRIVAL_ARMS,live=live_times(),cold=cold_start(),cold_arms=COLD_ARMS,latency=replay_costs(),budget=budget,budget_arms=BUDGET_ARMS,closed=CLOSED,osr=OSR,summary=scores,units=per,checks=p0,omission=omission_table,
                 slices=slices,transfer=dom,open=open_rows,changes=changes,cross=root.name,gate=gates.name)
    template=Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    text=template.replace('__JOINT_DATA__',json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    text=text.replace('__CROSS__',root.name).replace('__GATE__',gates.name)
    text=text.replace('__PILOT_BUDGET__',BUDGET['pilot']).replace('__CROSS_BUDGET__',BUDGET['cross'])
    dump('_omissions.csv',omission_table)
    dump('_strata.csv',slices)
    target.with_suffix('.html').write_text(text,encoding='utf8')
    print('Verified',len(scores),len(per),len(open_rows),len(omission_table),len(slices))


if __name__=='__main__':
    build()
