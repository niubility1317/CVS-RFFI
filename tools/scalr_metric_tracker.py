"""Fill the project tracker from immutable SCALR score tables. No predictor imports."""
import csv
from pathlib import Path
import sys
from statistics import mean


def track(folder, main):
    def load(name):
        with (folder/'results'/f'{name}.csv').open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    summary, costs, units, groups = map(load,('summary','costs','units','retention'))
    cold = main=='contrast' and not (folder/'results/heldout.csv').exists()
    held = [] if cold else load('heldout')
    anchor = 'identity' if cold else 'parallel'
    template = Path(__file__).resolve().parents[1]/'docs/PHASE2_METRIC_TRACKER_20261226.csv'
    with template.open(encoding='utf-8-sig') as f:
        header, *body = csv.reader(f)
    desc = {r[0]:r[:10] for r in body}
    with (folder/'metrics.csv').open('x',encoding='utf-8-sig',newline='') as f:
        out = csv.writer(f)
        out.writerow(header)
        for path in sorted(set(row['path'] for row in summary)):
            data = {(r['arm'],int(r['n'])):r for r in summary if r['path']==path}
            cells = [r for r in units if r['path']==path and r['arm']==main and int(r['n'])==20]
            scope = ('C0 零旧类支持 ' if cold else '')+', '.join(sorted(set(r['pool']+'/'+r['episode'] for r in cells)))
            scope += ' 独立复验' if '-confirm-' in folder.name else ' 开发面板'
            rx = '、'.join(sorted(set(r['rx'] for r in cells)))
            seeds = '、'.join(sorted(set(r['seed'] for r in cells)))
            def emit(code,n,value,ref='',refval='',note='summary.csv',count=len(cells)):
                labels = desc[code][:]
                if path=='S0Q0' and '恢复' in labels[6]:
                    fields = {'P04':'new','P05':'H','S08':'f1','S09':'floor'}
                    if ('R42',n) in data and (code=='P01' or code in fields):
                        reference = data['R42',n]
                        history = float(reference['old'])-a0 if code=='P01' else float(reference[fields[code]])
                        labels[6:8] = ['同单元 R42 原观测',round(history,6)]
                    else:
                        labels[6:8] = ['','']
                if code=='R05':
                    labels[4] = ('批量 1，含表征、域适应与分类，原观测、拒识关闭' if path=='S0Q0'
                                 else '批量 1，含恢复、表征、域适应与分类，拒识关闭')
                if cold:
                    labels[2] = 'C0'
                    labels[4] = labels[4].replace('B 阶段', 'A0 阶段').replace('B ', 'A0 ')
                    labels[3] = labels[3].replace('B 至 C', 'A0 至 C0')
                    labels[6:10] = ['C0 独立对照','','记录','']
                out.writerow(labels+[main,scope,rx,path,seeds+' K5',n+6,round(value,6),ref,refval,
                                        count,'results/'+note])
            a0 = float(data['A0',0]['old'])
            if not cold:
                emit('P01',0,float(data[main,0]['old'])-a0,'A0',a0)
            for n in (5,10,20):
                def value(key,arm=main):
                    return float(data[arm,n][key])
                for code, key in [('P02','added'),('P04','new'),('P05','H'),('S01','loss'),
                                  ('S02','internal'),('S03','displacement'),('S04','old_retention'),
                                  ('S08','f1'),('S09','floor')]:
                    emit(code,n,value(key),anchor,value(key,anchor))
                if n>5:
                    emit('S05',n,value('historical_retention'),anchor,value('historical_retention',anchor))
                    subset = [r for r in groups if r['path']==path and r['arm']==main and
                              int(r['n'])==n and r['group']=='historical']
                    lost = sum(int(r['to_batch'])+int(r['other_loss']) for r in subset)
                    if lost:
                        emit('S06',n,100*sum(int(r['to_batch']) for r in subset)/lost,
                             note='retention.csv',count=lost)
                for code, col, ref in [('P03','added','parallel'),('P06','H','R42'),('P07','H','parallel')]:
                    if cold:
                        continue
                    emit(code,n,value(col)-value(col,ref),ref,value(col,ref))
                for code,col in [('P08','delta'),('P09','added_delta')]:
                    if cold:
                        continue
                    h = [float(r[col]) for r in held if int(r['n'])==n and r['path']==path]
                    emit(code,n,mean(h),'仅旧类估计',0,'heldout.csv',len(h))
                match = [r for r in units if r['path']==path and r['arm']==main and int(r['n'])==n]
                emit('R02',n,min(mean(float(r['H']) for r in match if r['rx']==unit)
                                 for unit in set(r['rx'] for r in match)),note='units.csv')
                modes = [r for r in costs if r['path']==path and r['mode']==('joint' if main=='stable' else main)]
                emit('R03',n,mean(float(r['fit_s']) for r in modes if int(r['n'])==n),
                     note='costs.csv（拟合，不含特征提取）')
                if n==20 and all(v.get('b1_support_median_ms') for v in modes if int(v['n'])==20):
                    timed = [v for v in modes if int(v['n'])==20]
                    for key,desc_name in (('b1_support_median_ms','单元中位数的均值'),('b1_support_p95_ms','单元 P95 的均值')):
                        emit('R05',n,mean(float(v[key]) for v in timed),note='costs.csv（'+desc_name+'，支持探针、拒识关闭）')
                emit('R04',n,sum(int(r['bytes']) for r in modes if (int(r['n'])==n if cold else int(r['n'])<=n))/len(match),
                     note='costs.csv（独立状态）' if cold else 'costs.csv（累计注册链，不含共享前端）')


if __name__=='__main__':
    track(Path(sys.argv[1]),sys.argv[2])
