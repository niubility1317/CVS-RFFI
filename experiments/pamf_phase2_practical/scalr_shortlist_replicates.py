"""Aggregate the three matched support-only R15 runs without accessing query truth."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean,stdev
import sys


def rows(path):
    with path.open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


def combine(reports):
    paired = {}
    layout = None
    for path in reports:
        spec = json.loads((path/'experiment.json').read_text(encoding='utf-8'))
        seed, = spec['data']['matrix']['model_seeds']
        if seed in paired:
            raise ValueError('Repeated source seed')
        data = rows(path/'results'/'paired.csv')
        cells = {(int(r['n']),r['arm'],r['pool'],r['rx']):r for r in data}
        current = (spec['data']['split_id'], {k:int(v['query']) for k,v in cells.items()})
        if len(cells)!=len(data) or len(cells)!=594 or (layout is not None and current!=layout):
            raise ValueError('Unmatched split, method or physical query counts')
        layout = current
        paired[seed] = cells
    if set(paired)!={2026092701,2026092702,2026092703}:
        raise ValueError('Require all three prespecified R15 seeds')
    output = []
    for n,arm in sorted({key[:2] for key in layout[1]}):
        by_seed = defaultdict(list)
        for seed,bank in sorted(paired.items()):
            for (stage,name,pool,rx),row in bank.items():
                if (stage,name)!=(n,arm):
                    continue
                field = 'H' if n else 'old'
                control = bank[n,'parallel' if n else 'B_R',pool,rx]
                original = bank[n,'R42',pool,rx]
                by_seed[seed].append(dict(row,
                    versus_R42_pp=100*(float(row[field])-float(original[field])),
                    versus_parallel_pp=100*(float(row[field])-float(control[field])),
                    net_R42=int(row['correct'])-int(original['correct']),
                    net_parallel=int(row['correct'])-int(control['correct'])))
        if len(by_seed)!=3 or any(len(x)!=9 for x in by_seed.values()):
            raise ValueError('Incomplete paired stage')
        groups = list(by_seed.items())
        groups.append(('mean',[r for v in by_seed.values() for r in v]))
        for label,group in groups:
            result = dict(k=5,n=n,arm=arm,model_seed=label,cells=len(group),
                          physical_queries=sum(int(r['query']) for r in next(iter(by_seed.values()))),
                          evaluations=sum(int(r['query']) for r in group))
            for key in ('old','new','H','F1','floor','restricted','displacement','old_to_new',
                        'new_to_old','past_new','added'):
                result[key+'_pct'] = 100*mean(float(r[key]) for r in group) if group[0][key] else None
            for ref in ('R42','parallel'):
                metric='versus_'+ref+'_pp'
                result[metric] = mean(r[metric] for r in group)
                result['paired_seed_sd_'+ref+'_pp'] = (stdev(mean(r[metric] for r in v)
                    for v in by_seed.values()) if label=='mean' else None)
                result['wins_'+ref] = sum(r[metric]>0 for r in group)
                result['losses_'+ref] = sum(r[metric]<0 for r in group)
                result['net_'+ref] = sum(r['net_'+ref] for r in group)
                for axis in ('pool','rx'):
                    for value in sorted({r[axis] for r in group}):
                        result[axis+'_'+value+'_vs_'+ref+'_pp'] = mean(
                            r[metric] for r in group if r[axis]==value)
            output.append(result)
    return output


if __name__=='__main__':
    out = combine([Path(v) for v in sys.argv[2:]])
    with Path(sys.argv[1]).open('x',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(out[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(out)
