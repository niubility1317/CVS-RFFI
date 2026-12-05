"""Resume only the four missing core budget classifiers and reuse old scores."""
import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path
import statistics

from . import full_cohort as base
from . import independent_receiver as resources
from . import recovery
from . import three_seed_matrix as matrix

RUN='20261205-phase1-core-budget-f4-r01'
MODULE='experiments.pamf_advisor_supplements.core_f_completion'
OLD_MATRIX='20261205-phase1-pamf-star-b-advisor-m144-r03'
G_RUN='20261205-phase1-core-budget-dura-g3-r01'
BUDGETS=('budget630','budget3150','budget6300')
_ALL_ROWS=matrix.rows
_AVAILABLE=resources.available


def rows():
    result=[r for r in _ALL_ROWS() if r['setting']=='budget6300' and r['method'] in ('ssl','star_b')]
    if len(result)!=4:
        raise ValueError('Core classifier matrix must contain exactly four missing rows')
    return result


def available(runtime):
    ready=_AVAILABLE(runtime)
    path=Path(runtime['project'])/'runs'/G_RUN/'pipeline_state.json'
    if not path.is_file():
        return ready
    state=base._read(path)
    busy=set()
    for job in state.get('jobs',{}).values():
        pid=job.get('pid')
        if job.get('status')!='RUNNING' or not pid:
            continue
        try:
            if (Path('/proc')/str(pid)/'stat').read_text().split()[2]!='Z':
                busy.add(job.get('gpu'))
        except (FileNotFoundError,ProcessLookupError):
            pass
    return [gpu for gpu in ready if gpu not in busy]


def analyze(runtime, root):
    previous=Path(runtime['project'])/'runs'/OLD_MATRIX
    records=[]
    for setting in BUDGETS:
        for method in ('ssl','star_b'):
            for seed in (matrix.ORIGINAL_SEED,*matrix.NEW_SEEDS):
                name=f'{setting}-{method}-s{seed}'
                paths=(root/'readouts'/name/'scores'/'scores.json',previous/'readouts'/name/'scores'/'scores.json')
                source=next((p for p in paths if p.is_file()),None)
                if source is None:
                    raise ValueError('Missing core score: '+name)
                result=base._read(source)
                if (result.get('row_id')!=name or result.get('model_seed')!=seed or result.get('truth_last') is not True
                        or result.get('target_feedback_forbidden') is not True):
                    raise ValueError('Core score identity differs: '+name)
                for task in matrix.TASKS:
                    selected=[r for r in result['results'] if r['test']==task and r['readout']=='raw' and r['dimension']=='overall']
                    if {r['view'] for r in selected}!=set(matrix.VIEWS):
                        raise ValueError('Core score scenes incomplete: '+name)
                    for r in selected:
                        records.append(dict(setting=setting,method=method,model_seed=seed,task=task,
                            view=r['view'],count=r['count'],accuracy=r['accuracy'],macro_f1=r['macro_f1']))
                    six=[r for r in selected if r['view'] in base.VIEWS[1:]]
                    records.append(dict(setting=setting,method=method,model_seed=seed,task=task,
                        view='six_practical_mean',count=six[0]['count'],accuracy=statistics.mean(r['accuracy'] for r in six),
                        macro_f1=statistics.mean(r['macro_f1'] for r in six)))
    groups=defaultdict(list)
    for record in records:
        groups[(record['setting'],record['method'],record['task'],record['view'])].append(record)
    summary=[]
    for key,values in groups.items():
        if {v['model_seed'] for v in values}!={matrix.ORIGINAL_SEED,*matrix.NEW_SEEDS} or len({v['count'] for v in values})!=1:
            raise ValueError('Three matched core seeds required')
        row=dict(zip(('setting','method','task','view'),key),seed_n=3,count=values[0]['count'])
        for metric in ('accuracy','macro_f1'):
            row[metric+'_mean']=statistics.mean(v[metric] for v in values)
            row[metric+'_sd']=statistics.stdev(v[metric] for v in values)
        summary.append(row)
    output=root/'analysis'
    output.mkdir(exist_ok=False)
    for name,data in (('per_seed.csv',records),('summary.csv',summary)):
        with (output/name).open('x',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    base._write(output/'complete.json',dict(status='ANALYZED',settings=3,methods=['PAMF','STAR B'],
        model_seeds=3,truth_last=True,target_feedback_forbidden=True))


def activate():
    matrix.RUN=RUN
    matrix.rows=rows
    matrix.existing_rows=lambda: []
    matrix.analyze=analyze
    recovery.RUN=RUN
    recovery.MODULE=MODULE
    resources.available=available


def dispatch(config):
    activate()
    return recovery.dispatch(config)


def smoke(config):
    activate()
    return recovery.smoke(config)


def train(config):
    activate()
    return recovery.train(config)


def predict(config):
    activate()
    return recovery.predict(config)


def score(config):
    return recovery.score(config)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('dispatch','smoke','train','predict','score'))
    parser.add_argument('--config',required=True)
    args=parser.parse_args()
    globals()[args.action](base._read(args.config))
