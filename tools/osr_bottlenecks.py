"""Post-score attribution. Only read frozen predictions, support and aligned query features.

No fitting, threshold search or new classifier output. Native/CCA comparisons
measure the rank of a true registered support centroid under equal cosines.
"""
import csv
import sys
import numpy as np

from experiments.osr.cycle_pair import cached_prefix
from experiments.osr.r17_adapter import official
from experiments.osr.score import methods, verify_predictions
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime

OLD = official.dual.r.OLD
SIZES = (6, 11, 16, 26)


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def geometry(q, bank, offset):
    # Match support count, class set, phase aggregation and cosine geometry.
    # The blocks are the frozen PAMF C8 outputs and their C8 residual-CCA mappings.
    out = {}
    for label, base in [('mapped',offset), ('native',offset+8)]:
        cosine = []
        for j in range(base,base+8):
            mean = unit(bank[:,:,j].mean(1,dtype=float))
            cosine.append(unit(q[:,j].astype(float))@mean.T)
        out[label+'_id'] = cosine[0]
        out[label+'_eight'] = np.mean(cosine,axis=0)
    return out


def within(z, truth, n):
    split = truth < OLD
    winner = z[:,:OLD].argmax(1)
    if n>OLD:
        winner[~split] = OLD+z[~split,OLD:n].argmax(1)
    return winner


def diagnose(truth, z, pred, n):
    right = within(z,truth,n)
    same = (truth<OLD)==(pred<OLD)
    assert np.array_equal(right[same],pred[same])
    hit = truth==pred
    route = ~same & (right==truth)
    rank = right!=truth
    np.testing.assert_array_equal(hit.astype(int)+route+rank, np.ones(len(hit)))
    return hit,route,rank,~same


def main(config):
    cfg, _, root = runtime(config)
    assert read(root/'summary/status.json')['complete'] and OLD==6 and tuple(cfg['stages'])==SIZES
    ids, outputs = verify_predictions(root, cfg)
    arms, primary = methods(cfg)
    j = arms.index(primary)
    truth = read(root.parent/cfg['reference_run']/'private/truth.json')
    records = {r['id']:r for r in truth['queries']}
    assert len(ids)==len(records)==1728 and set(records)==set(ids)
    y = np.array([records[i]['y'] for i in ids])
    assert np.array_equal(np.bincount(y),np.full(36,48))
    q = cached_prefix(root.parent/cfg['mirror_ref']/'prediction-input','query',ids)
    writer = csv.writer(sys.stdout,lineterminator='\n')
    keys = ['hit','route_only','rank_error','wrong_group','lost_correct','accept_wrong','reject_wrong',
            'correct_accept','retained','prior_lost','prior_gain']
    geom_keys = ['native_id','mapped_id','native_eight','mapped_eight']
    writer.writerow(['path','n','role','count',*keys,*geom_keys,*['within_'+k for k in geom_keys]])
    for path,offset in (('raw',0),('dura',21)):
        for step, n in enumerate(SIZES):
            last = SIZES[step-1] if step else OLD
            previous = outputs[path,last][0]
            pred, scores = outputs[path,n]
            with np.load(root.parent/cfg['classifier_ref']/path/f'pred-{n}.npz',allow_pickle=False) as head:
                z = head['raw_scores']
                assert np.array_equal(ids,head['ids']) and head['names'].tolist()==truth['roster'][:n]
                with np.load(root/'osr'/f'state-{n}.npz',allow_pickle=False) as bank:
                    assert np.array_equal(bank['names'],head['names'])
                    geom = geometry(q,bank['support'],offset)
            hit, route, rank, wrong = diagnose(y,z,pred,n)
            live = scores[:,j]>=0
            common = y<last
            prior_hit = previous==y
            events = [hit,route,rank,wrong,hit&~live,~hit&live,~hit&~live,hit&live,
                      common&prior_hit&hit,common&prior_hit&~hit,common&~prior_hit&hit]
            events += [geom[k].argmax(1)==y for k in geom_keys]
            events += [within(geom[k],y,n)==y for k in geom_keys]
            for role, mask in [('all',y<n),('old',y<OLD),('history',(y>=OLD)&(y<last)),
                               ('batch',(y>=last)&(y<n)),('incremental',(y>=OLD)&(y<n)),
                               ('previous',common)]:
                if not mask.any():
                    continue
                counts = [int((mask&e).sum()) for e in events]
                assert sum(counts[:3])==mask.sum() and sum(counts[4:8])==mask.sum()
                writer.writerow([path,n,role,int(mask.sum()),*counts])


if __name__=='__main__':
    main(sys.argv[1])
