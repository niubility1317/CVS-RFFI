"""Compare previously exposed OSR workpoints without selecting a threshold."""
import csv
import json
import sys
from pathlib import Path


def compare(folder):
    assert folder.name.endswith('-r51')
    data=[]
    for i in range(21,52):
        src=folder.with_name(folder.name[:-2]+str(i))/'results'
        info=json.loads((src/'status.json').read_text('utf8'))
        assert info['complete'] and info['queries']==1728
        if i>21:
            assert info['classifier_ref']==folder.name[:-2]+'21'
        with (src/'metrics.csv').open(encoding='utf-8-sig') as f:
            raw=list(csv.DictReader(f))
        for r in raw:
            if r['n']!='26' or r['path']!='dura' or r['subset']!='all':
                continue
            row=dict(round=i,arm=r['arm'],primary=int(info['primary']==r['arm']))
            for k in ('B','C','A','W','loss','R','auc','H','oscr','upper_R'):
                row[k]=float(r[k])
            assert abs(row['B']-691/1248)<1e-10
            assert abs(row['A']+row['W']-row['C'])<1e-10
            data.append(row)
    assert len(data)==248
    pre=[r for r in data if r['round']<=47]
    assert len(pre)==216
    for name in ('auc','H','upper_R','R'):
        b=max(pre,key=lambda a:a[name])
        print(name,b['round'],b['arm'],b[name])
    with (folder/'results/historical_comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(data)


if __name__=='__main__':
    compare(Path(sys.argv[1]))
