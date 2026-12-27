"""P01 K5 support-only replay for admitting new identities, no query or scorer inputs."""
from pathlib import Path
import argparse
import csv
import json
from dataclasses import replace
import numpy as np
from experiments.pamf_phase2_practical.milkr import scalr_subband as m,scalr_cohort as held, scalr_witness as candidate, scalr_cycle as cycle, scalr_coherent as coherent, scalr_endorse as dual, scalr_periodic as periodic, scalr_revision as revision, scalr_quorum as quorum, scalr_rephase as rephase, scalr_exchange as exchange, scalr_concord as concord, scalr_prism as prism


def replay(root,rx,*,multi_delay=False,adaptive=False,corroborate=False,rephase_mode=False,width_only=False,exchange_mode=False,concord_mode=False,prism_mode=False):
    concord_mode |= prism_mode
    exchange_mode |= concord_mode
    rephase_mode |= exchange_mode
    adaptive |= rephase_mode
    path=Path("S0Q0")/rx
    with np.load(root/'20261226-phase2-scalr-local-mix03-s2026092701-r20'/path/'local-20.npz',allow_pickle=False) as a:
        y,ids,fixed=a['y'],a['ids'],json.loads(a['fixed'].item())
        stage=a['version'].item()
        features={k[2:]:a[k] for k in a.files if k.startswith('f_')}
    with np.load(root/'20261226-phase2-scalr-wave-mix03-s2026092701-r28'/path/'wave-20.npz',allow_pickle=False) as a:
        if stage!=a['stage'].item() or not stage.startswith('20261226-phase2-scalr-local-mix03-s2026092701-r20/S0Q0/'):
            raise ValueError('Bad raw support mapping')
        x=np.stack((a['support'].real,a['support'].imag),1)
    assert np.array_equal(y,np.repeat(np.arange(26),5)) and len(set(ids))==130
    order=np.arange(6,26)
    schedules=[order,order.reshape(5,4).T.ravel(),np.random.default_rng(3811).permutation(order)]
    for index,new in enumerate(schedules):
        for j,part in enumerate([new,*new.reshape(4,5)]):
            tx=np.r_[np.arange(6),part]
            use=np.concatenate([np.flatnonzero(y==i) for i in tx])
            labels=np.repeat(np.arange(len(tx)),5)
            plan=(6,11,16,26) if len(tx)==26 else (6,11)
            methods=('cycle',*coherent.NAMES,*dual.NAMES) if multi_delay else ('band_free',*candidate.NAMES,*cycle.NAMES)
            if adaptive:
                methods=('endorse',*periodic.NAMES,*revision.NAMES)
                if corroborate:
                    methods=('endorse','periodic','revision',*quorum.NAMES)
                if rephase_mode:
                    methods=('endorse','periodic','revision','phase_old','phase_off','rephase')
                    if exchange_mode:
                        methods+=exchange.NAMES
                        if concord_mode:
                            methods+=concord.NAMES
                            if prism_mode:
                                methods+=prism.NAMES
            correct={key:np.zeros(len(labels),bool) for key in methods}
            if rephase_mode:
                initial=np.zeros(len(labels),bool)
                early=initial.copy()
                restricted={key:initial.copy() for key in methods}
            for tr,te in m.wave.physical_folds(labels,ids[use]):
                chain,committees=[],[]
                first=0
                test=held.subset(features,use[te])
                signal=x[use[te]]
                bank=None
                for n in plan:
                    a=tr[(labels[tr]>=first)&(labels[tr]<n)]
                    assert not set(a).intersection(te)
                    item=held.inner_step(held.subset(features,use[a]),labels[a],ids[use[a]],fixed,chain)
                    chain.append(item)
                    committees.append(m.parent.votes.Committee.fit(item) if first else None)
                    bank=m.wave.Wave.append(item,x[use[a]],bank)
                    model=(coherent if multi_delay or adaptive else candidate).Bank.fit(replace(item,path='S0Q0'),bank)
                    s=m.wave.project(signal)
                    cross=model.kernel(s,bank.support)
                    local,_=model.evidence(cross)
                    if adaptive:
                        op=periodic.Mapping.fit(bank.support,m.gram(bank.support,bank.support)[0],item.y)
                        ph,joint=op.scores(s,cross[0])
                    if rephase_mode:
                        shared={}
                        kernels={}
                        gram=m.gram(bank.support,bank.support)[0]
                        for mode,mask in [('joint',np.ones(len(item.y),bool)),('old',item.y<6)]:
                            probe=rephase.Adaptation.fit(bank.support,item.y,gram,mask,mode)
                            if exchange_mode:
                                g=exchange.auxiliary(probe,bank.support,gram,training=True)
                                t,_,shared[mode]=exchange.auxiliary(probe,s,cross[0])
                                kernels[mode]=g,t
                            else:
                                shared[mode]=probe.scores(s,cross[0])
                        if exchange_mode:
                            combined=[(a+b)/2 for a,b in zip(kernels['joint'],kernels['old'],strict=True)]
                            geom=exchange.Geometry.fit(combined[0],item.y).distances(combined[1])[-1]
                            anchor=exchange.Geometry.fit(kernels['old'][0],item.y).distances(kernels['old'][1])[-1]
                        if concord_mode:
                            common=concord.context_kernel(item.features,item.features,bank.support,bank.support,
                                                          m.gram(bank.support,bank.support))
                            query=concord.context_kernel(test,item.features,s,bank.support,cross[:2])
                            def multiview(pair):
                                g,q=pair
                                space=exchange.Geometry.fit(.25*(common+g),item.y,embedding_weight=2.)
                                return space.distances(.25*(query+q))
                            four,old_four=multiview(combined),multiview(kernels['old'])
                            if prism_mode:
                                common,_,signal_g=prism.contexts(item.features,item.features,bank.support,bank.support,
                                                                 m.gram(bank.support,bank.support))
                                query,_,signal_q=prism.contexts(test,item.features,s,bank.support,cross[:2])
                                native,old_native=multiview(combined),multiview(kernels['old'])
                                space=exchange.Geometry.fit((signal_g+combined[0])/3,item.y,embedding_weight=2.)
                                only_signal=space.distances((signal_q+combined[1])/3)
                        if width_only:
                            from tools.scalr_rephase_donors import width_transfer
                            shared['joint']=width_transfer(bank.support,item.y,gram,item.y<6).scores(s,cross[0])
                    wave=bank.evaluate(signal)[2]
                    choices,_,point,_=m.parent.votes.infer(chain,committees,test)
                    fused=wave+.5*point
                    if first:
                        extra=model.spectral.evaluate(signal)[0]
                        now=.25*m.wave.fuse(choices['resample'],wave,True)+.75*fused
                        updated=now+.5*extra.mean(0)+1.5*local
                        if adaptive:
                            ev,_=model.estimate(cross)
                            scores['endorse']=dual.advance(scores['endorse'],updated,point,ev[2:4],
                                                           ev[4],test['teacher_probs'],'endorse')
                            if rephase_mode:
                                for key in ('phase_old','phase_off','rephase'):
                                    aux=shared['old' if key=='phase_old' else 'joint']
                                    scores[key]=rephase.advance(scores[key],origin,prior,updated,point,ph,joint,
                                                                test['teacher_probs'],aux,correct_old=key!='phase_off')
                            if exchange_mode:
                                for key in exchange.NAMES:
                                    metric=anchor if key=='exchange_anchor' else geom
                                    scores[key]=exchange.advance(scores[key],origin,prior,updated,point,ph,joint,
                                                                 test['teacher_probs'],shared['joint'],shared['old'],metric,key)
                            if concord_mode:
                                for key in concord.NAMES:
                                    dist=old_four if key=='concord_anchor' else four
                                    scores[key]=concord.advance(scores[key],origin,prior,updated,point,ph,joint,
                                                                 test['teacher_probs'],shared['joint'],shared['old'],dist,key)
                            if prism_mode:
                                for key in prism.NAMES:
                                    geom_dist,guard=native,four
                                    if key=='prism_anchor':
                                        geom_dist,guard=old_native,old_four
                                    if key=='prism_raw':
                                        geom_dist=only_signal
                                    scores[key]=prism.advance(scores[key],origin,prior,updated,point,ph,joint,
                                                              test['teacher_probs'],shared['joint'],shared['old'],geom_dist,guard,key)
                            if corroborate:
                                peak=quorum.nearest(op.basis,item.y,op.profile.transform(s),cross[0])
                                for key in quorum.NAMES:
                                    scores[key]=quorum.advance(scores[key],updated,point,ph,joint,
                                                               test['teacher_probs'],prior,peak,key)
                            for key in (('periodic',) if corroborate or rephase_mode else periodic.NAMES):
                                scores[key]=periodic.advance(scores[key],updated,point,ph,joint,
                                                              test['teacher_probs'],key)
                            for key in (('revision',) if corroborate or rephase_mode else revision.NAMES):
                                scores[key]=revision.advance(scores[key],updated,point,ph,joint,
                                                             test['teacher_probs'],prior,key)
                        elif multi_delay:
                            ev,_=model.estimate(cross)
                            scores['cycle']=cycle.advance(scores['cycle'],updated,point,ev[:2],'cycle')
                            for module in (coherent,dual):
                                for key in module.NAMES:
                                    scores[key]=module.advance(scores[key],updated,point,ev[2:4],
                                                               ev[4],test['teacher_probs'],key)
                        else:
                            sharp=updated+.5*model.sharpen(cross)[0]
                            g=cycle.phase_gram(bank.support,bank.support)
                            weights,bias=m.wave.fit_operators(g,item.y,('joint',))
                            val=m.wave.evidence(cycle.phase_gram(s,bank.support),weights,bias)
                            delay=.75*m.normalize(val[:,0])+.25*m.normalize(val[:,1])
                            for key in cycle.NAMES:
                                scores[key]=cycle.advance(scores[key],updated,point,delay,key)
                            scores['band_free']=m.free_scores(scores['band_free'],updated)
                            for key in candidate.NAMES:
                                scores[key]=candidate.advance(scores[key],updated if key=='w_vote' else sharp,point,key)
                    else:
                        base=2.5*choices['resample']+fused+.5*local
                        scores={key:base for key in correct}
                        if adaptive:
                            prior=base.argmax(1)
                            for key in (methods[1:] if corroborate or rephase_mode else ('period_early','periodic',*revision.NAMES)):
                                scores[key]=base+ph.mean(0)+joint
                            if rephase_mode:
                                origin=scores['revision']
                                initial[te]=origin.argmax(1)==labels[te]
                                early[te]=(origin+shared['joint']).argmax(1)==labels[te]
                    first=n
                for key in scores:
                    correct[key][te]=scores[key].argmax(1)==labels[te]
                    if rephase_mode:
                        restricted[key][te]=scores[key][:,:6].argmax(1)==labels[te]
            for key,z in correct.items():
                row=dict(rx=rx,schedule=index,block=j,classes=len(tx),method=key,
                           old_correct=int(z[:30].sum()),old_n=30,new_correct=int(z[30:].sum()),new_n=len(z)-30)
                if rephase_mode:
                    row.update(B=int(initial.sum()),early=int(early.sum()),R=int(restricted[key].sum()),
                               fixed=int((~initial&restricted[key]).sum()),broken=int((initial&~restricted[key]).sum()))
                if width_only:
                    row['method']={'rephase':'width_only','phase_off':'width_off'}.get(key,key)
                yield row


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path,help='Parent of the two original R20 and R28 support exports')
    parser.add_argument('output',type=Path)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--width-only',action='store_true',help='Vary only the auxiliary phase bandwidth')
    group.add_argument('--prism',action='store_true',help='R76 separate PAMF features')
    group.add_argument('--concord',action='store_true',help='R74 four-view competition')
    group.add_argument('--exchange',action='store_true',help='R72 paired maps and class geometry')
    group.add_argument('--rephase',action='store_true',help='R70 correction and shared-map controls')
    group.add_argument('--quorum',action='store_true',help='Compare R68 under the same physical folds')
    group.add_argument('--periodic',action='store_true',help='Replay R60 and R64 arms against R57')
    group.add_argument('--multi-delay',action='store_true',help='Replay the R54 and R57 arms against R52')
    args=parser.parse_args()
    rows=[v for rx in ('1-1','14-7') for v in replay(args.root,rx,multi_delay=args.multi_delay,adaptive=args.periodic or args.quorum or args.rephase or args.width_only or args.exchange,
             corroborate=args.quorum,rephase_mode=args.rephase or args.width_only or args.exchange,
             width_only=args.width_only,exchange_mode=args.exchange,concord_mode=args.concord,prism_mode=args.prism)]
    with args.output.open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
