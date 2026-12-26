"""Post-score audit of the fixed primary against matched R43. Never imported for prediction."""
import csv
import json
from pathlib import Path
import sys

LABELS = {'old':'初始旧类召回','new':'累计新类召回','H':'闭集 H','f1':'宏 F1','floor':'最弱类召回',
          'historical':'历史新增召回','added':'本批新增召回','loss':'旧类累计损失',
          'old_retention':'原旧正确保持率','historical_retention':'历史新增正确保持率'}


def build(folder,arm):
    results = folder/'results'
    meta = json.loads((folder/'experiment.json').read_text(encoding='utf-8'))
    verdict = json.loads((results/'verdict.json').read_text(encoding='utf-8'))['S0Q0']
    with (results/'units.csv').open(encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f) if r['path']=='S0Q0' and r['arm'] in (arm,'spectral')]
    pairs = {(r['pool'],r['episode'],r['rx'],r['seed'],int(r['n']),r['arm']):r for r in rows}
    if len(pairs)!=len(rows) or len(rows)!=8*len(meta['rows']):
        raise ValueError('Incomplete or duplicate R43 comparison')
    for key,r in pairs.items():
        if r['count']!=pairs[key[:-1]+('spectral',)]['count']:
            raise ValueError('Unmatched complement')
    def avg(n,method,field):
        cells = [float(r[field]) for r in rows if int(r['n'])==n and r['arm']==method]
        if len(cells)!=len(meta['rows']):
            raise ValueError('Missing receiver')
        return sum(cells)/len(cells)
    content = []
    for n in (0,5,10,20):
        fields = ['old','f1','floor']
        if n:
            fields += ['new','H','added','old_retention','loss']
        if n>5:
            fields += ['historical','historical_retention']
        for field in fields:
            before,now = [avg(n,m,field) for m in ('spectral',arm)]
            if field.endswith('retention'):
                target = 100.
                rule = '保持率达到100%'
            elif field=='loss':
                target = before*.9
                rule = '相对降低10%'
            else:
                target = before*1.1
                rule = '相对提高10%'
            benefit = (before-now if field=='loss' else now-before)
            eligible = now<=target if field=='loss' else now>=target
            content.append(dict(n=n,metric=field,label=LABELS[field],rule=rule,baseline=before,value=now,
                change_pp=now-before,relative_benefit_pct=100*benefit/before if before else None,
                required=target,remaining_pp=max(0.,now-target if field=='loss' else target-now),met=eligible))
    if abs(avg(20,arm,'H')-verdict['H'])>1e-8:
        raise ValueError('Primary mismatch')
    with (results/'vs_r43.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        out = csv.DictWriter(stream,fieldnames=list(content[0]))
        out.writeheader()
        out.writerows(content)
    return content


if __name__=='__main__':
    for row in build(Path(sys.argv[1]),sys.argv[2]):
        print(row['n'],row['metric'],*[round(row[k],4) for k in
              ('baseline','value','change_pp','required','remaining_pp')],row['met'])
