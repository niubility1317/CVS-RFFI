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


def main(config,overlap=False,by_day=False):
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
    if cfg['verifier'] in ('local_exposure','transfer_strength'):
        features=read(root.parent/cfg['axis_ref']/'osr/complete.json')
        assert features['parent']==cfg['parent'] and features['model_seed']==cfg['seed']
        mirror=cfg['axis_ref'].removesuffix('47')+'45'
        assert cfg['axis_ref'].endswith('-r47')
    else:
        mirror=cfg['mirror_ref']
    q = cached_prefix(root.parent/mirror/'prediction-input','query',ids)
    writer = csv.writer(sys.stdout,lineterminator='\n')
    keys = ['hit','route_only','rank_error','wrong_group','lost_correct','accept_wrong','reject_wrong',
            'correct_accept','retained','prior_lost','prior_gain']
    geom_keys = ['native_id','mapped_id','native_eight','mapped_eight']
    if by_day:
        assert overlap
        day = np.array([records[i]['day'] for i in ids])
        partitions = [('all',np.ones(len(ids),bool))]+[(d,day==d) for d in np.unique(day)]
        assert len(partitions)==3
        for _,selected in partitions[1:]:
            assert np.array_equal(np.bincount(y[selected]),np.full(36,24))
    if overlap:
        writer.writerow(['path','n','role','count','native','mapped','head','accepted',
                         'only_map_fixed','map_broke','head_fixed','head_broke',
                         'rank_miss_both','rank_miss_mapped_hit','rank_miss_native_hit',
                         'triple_error','triple_error_live','head_gain_live','head_loss_live',
                         'only_route_live','mapped_live','native_live','head_live'] + (['day','route','rank','rank_live','hit_rejected'] if by_day else []))
    else:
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
                if overlap:
                    a,b=[geom[k].argmax(1)==y for k in ('native_eight','mapped_eight')]
                    u,v=[within(geom[k],y,n)==y for k in ('native_eight','mapped_eight')]
                    all_missed=~a&~b&~hit
                    flags=[a,b,hit,live,~a&b,a&~b,~b&hit,b&~hit,rank&~u&~v,
                           rank&v,rank&u,all_missed,all_missed&live,~b&hit&live,
                           b&~hit&live,route&live,b&live,a&live,hit&live]
                    counts=[int((mask&e).sum()) for e in flags]
                    assert counts[1]-counts[0]==counts[4]-counts[5]
                    assert counts[2]-counts[1]==counts[6]-counts[7]
                    assert counts[-1]-counts[-3]==counts[13]-counts[14]
                if by_day:
                    for label,selected in partitions:
                        subset = mask & selected
                        totals = [int((subset & flag).sum()) for flag in flags]
                        extra = [int((subset & flag).sum()) for flag in (route,rank,rank & live,hit & ~live)]
                        assert totals[2]+extra[0]+extra[1]==subset.sum()
                        assert totals[3]==int((subset & route & live).sum())+extra[2]+totals[-1]
                        assert totals[2]==totals[-1]+extra[3]
                        writer.writerow([path,n,role,int(subset.sum()),*totals,label,*extra])
                else:
                    writer.writerow([path,n,role,int(mask.sum()),*counts])


if __name__=='__main__':
    main(sys.argv[1],overlap='--overlap' in sys.argv[2:],by_day='--by-day' in sys.argv[2:])
