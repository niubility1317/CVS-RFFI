"""Decompose the rejection shared by all names at the frozen operating point, after scoring."""
from pathlib import Path
import sys
import json
import numpy as np
from experiments.pamf_phase2_practical.io import read,require
from experiments.osr.score import weights,ranking


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    status=read(root/'summary/status.json')
    require(status['complete'] and status['classifier_ref']==cfg['classifier_ref']
            and status['candidate_conditioned'],'Completed R88 verification required')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids,y,days=[np.array([v[k] for v in truth['queries']]) for k in ('id','y','day')]
    out=[]
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        with np.load(root/'osr'/f'choices-{n}.npz') as g, np.load(root/'osr'/f'pred-{n}.npz') as f, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as h:
            require(all(str(x['split'])==sid and np.array_equal(x['ids'],ids) and
                        x['names'].tolist()==truth['roster'][:n] for x in (g,f,h)) and
                    str(h['arm'])=='neighbor' and f['arms'][4]=='exact_offset','Wrong panel or control')
            pred,table,b=h['y'],g['claims'],f['score'][:,4]
            idx=np.arange(len(y))
            require(np.array_equal(table[idx,pred],f['score'][:,-3:]),'Mismatched nominations')
            for i,arm in enumerate(f['arms'][-3:].tolist()):
                z=table[:,:,i]
                d=z-b[:,None]
                best=d.max(1)
                positive=d[idx,pred]>=0
                yes=z[idx,pred]>=0
                for day in ['all',*np.unique(days)]:
                    mask=days==day if day!='all' else np.ones(len(y),bool)
                    u=weights(y,mask&(y>=n))
                    for key,group in [('hit',y==pred),('miss',(y<n)&(y!=pred)),('known',y<n),('unknown',y>=n)]:
                        sel=mask&group
                        count=lambda flag:int((sel&flag).sum())
                        def auc(s):
                            return None if key=='unknown' else ranking(s,weights(y,sel),u,y==pred)['auc']
                        out.append(dict(n=n,day=day,role=key,arm=arm,size=count(True),accepted=count(yes),
                            no_name_pass=count(z.max(1)<0),shared_only=count((z.max(1)<0)&(best>=0)),
                            both_negative=count((b<0)&(best<0)),local_only=count((z.max(1)<0)&(b>=0)),
                            shared_overrule=count(~yes&positive),positive_override=count(yes&~positive),
                            both_accept=count(yes&positive&(b>=0)),both_reject=count((b<0)&~positive),
                            global_auc=auc(b),local_auc=auc(d[idx,pred]),local_max_auc=auc(best),actual_auc=auc(z[idx,pred])))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
