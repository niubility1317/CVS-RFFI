"""Post-score only. Count directional prediction changes between two fixed R14 arms."""
import csv
from pathlib import Path
import sys
import numpy as np
from experiments.pamf_phase2_practical.scalr_stability_readout import read, require


def transfers(y,first,second,classes):
    size = len(classes)
    changed = first!=second
    key = first[changed].astype(np.int64)*size+second[changed]
    outcome = np.where(y[changed]==first[changed],0,np.where(y[changed]==second[changed],1,2))
    cube = np.bincount(3*key+outcome,minlength=size*size*3).reshape(size,size,3)
    for a,b in zip(*np.where(cube.sum(2))):
        lost,gained,neither = cube[a,b]
        yield [classes[a],classes[b],'rank' if (a<6)==(b<6) else 'switch',
               int(gained),int(lost),int(neither),int(gained-lost)]


def main(config):
    cfg=read(Path('configs')/config)
    top=Path.cwd().parents[1]
    root=top/'runs'/cfg['run_id']
    closed=read(root/'predictions_complete.json')
    jobs=[(p,rx) for p,group in cfg['pools'].items() for rx in group]
    require(cfg['solver']=='actions' and closed['status']=='ALL_PREDICTIONS_FIXED' and
            closed['units']==len(jobs) and all(read(root/p/rx/'scores/complete.json')['status']
            =='SCORED_COMPLETE' for p,rx in jobs),'Finish scoring first')
    rt=read(top/'releases'/(cfg['parent']+'-release')/'runtime.json')
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(('pool','rx','n','from_prediction','to_prediction','type','corrected','lost','neither','net'))
    for p,rx in jobs:
        base=root/p/rx
        scores=read(base/'scores/metrics.json')
        require(scores['truth_last'] and not scores['target_feedback'] and
                scores['model_seed']==cfg['seed'] and scores['capsule_id']==read(
                base/'predictions/complete.json')['capsule_id'],'Mismatched scores')
        with np.load(Path(rt['data_root'])/'score_only'/p/cfg['mix']/(rx+'.npz')) as truth:
            labels=truth['labels']
        for index,n in enumerate(cfg['sessions'],1):
            sid=cfg['pools'][p][rx]['5'][index]
            values=[]
            for name in ('parallel','full'):
                row,=[r for r in scores['rows'] if r['split_id']==sid and r['arm']==name]
                require(row['new_count']==n and row['input_path']=='S0Q0','Wrong split')
                with np.load(base/'predictions'/row['prediction']) as pred:
                    if not values:
                        ids,classes=pred['query_indices'],row['registered_classes']
                    require(np.array_equal(ids,pred['query_indices']) and
                            classes==row['registered_classes'],'Unmatched query or labels')
                    values.append(pred['predicted_indices'])
                    require(int((values[-1]==labels[ids]).sum())==row['metrics']['correct'],
                            'Score mismatch')
            for fields in transfers(labels[ids],*values,classes):
                out.writerow([p,rx,n,*fields])


if __name__=='__main__':
    main(sys.argv[1])
