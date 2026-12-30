"""CPU-only handoff test. Frozen SCALR predictions and PAGR-only OSR verifiers."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

from .io import read,write,require
from . import scalr_corroborate_run as upstream, scalr_transfer_run as src, scalr_dual as dual
from .scalr_shared_run import context
from .scalr_paired_handoff import load
from . import scalr_robust_handoff as robust
from .scalr_verified_choice import (choose,route_scores,roster_scores,ROSTER_ANCHORS,
                                    CONDITIONAL,LATEST_ROUTES,verified_routes)


MODULE='experiments.pamf_phase2_practical.scalr_handoff_panel'
SOURCE='20261230-phase2-scalr-background-wisig-s2026092701-r109'
REFERENCES={"R182":"20261230-phase2-osr-aligned-wisig-s2026092701-r182","R204":"20261230-phase2-osr-aligned-wisig-s2026092701-r204","R213":"20261230-phase2-osr-aligned-wisig-s2026092701-r213","R214":"20261230-phase2-osr-aligned-wisig-s2026092701-r214"}
VERIFIERS={
    'R182':('locked_clipped','aligned-prepared-v1'),
    'R204':('locked_protect_guarded','aligned-protected-cohort-v1'),
    'R213':('locked_exposure_robust','aligned-arrival-errors-v1'),
    'R214':('locked_matchedsel_conditioned','aligned-matched-selection-v1')
}
NOMINATIONS=('raw','mem_direct','memory','guard_direct','guarded','bg_direct','background')
POLICIES=(*NOMINATIONS,'raw_guarded','raw_background','guarded_background',
          'choose_score','choose_both','choose_either','strict_choice')


MORE=('sd_direct','spectral_domain','pe_direct','prefix_evidence')
ROUTES=(*POLICIES,*MORE,'raw_spectral','raw_prefix','match_prefix','route_agreement','route_strict',
        'route_selective','route_held')
CURRENT='20261230-phase2-scalr-prefix-evidence-wisig-s2026092701-r114'


LATEST=('orig_direct','originals')
UPDATED='20261230-phase2-scalr-originals-wisig-s2026092701-r117'
ADDITIONAL={
    'R215':('locked_history_paired','aligned-joint-history-v1'),
    'R216':('locked_entry_conditional','aligned-entry-cohort-v1'),
    'R217':('locked_revision_stable','aligned-paired-revision-v1'),
    'R218':('locked_sphere_mixture','aligned-spherical-identity-v1'),
    'R219':('locked_tangent_tangent','aligned-tangent-identity-v1'),
    'R220':('locked_history_paired','aligned-osr-shared-readout-v1'),
    'R221':('locked_withinpair_residual','aligned-conditional-alignment-v1'),
    'R222':('locked_radius_initial','aligned-orbit-radius-v1'),
    'R223':('locked_setlog_set','aligned-set-logistic-v1'),
    'R224':('locked_projectedset_direction','aligned-projected-roster-v1'),
}
EXTENDED={
    'R225':('locked_ipr_conditional','aligned-impostor-precision-v1'),
    'R226':('locked_pattern_pattern','aligned-roster-signature-v1'),
    'R227':('locked_spur_cubic','aligned-edge-coupling-v1'),
    'R229':('locked_ntilt_tilted','aligned-nested-tilt-v1'),
    'R231':('locked_angmem_joint','aligned-angular-member-v1'),
    'R232':('locked_premix_balanced','aligned-prequential-mix-v1'),
    'R233':('locked_twosc_full','aligned-two-scatter-v1'),
    'R234':('locked_ppr_null','aligned-packet-precision-v1'),
    'R235':('locked_arrivalp_conditional','aligned-prior-arrival-v1'),
    'R236':('locked_bgal_sink','aligned-balanced-gallery-v1'),
    'R238':('locked_vote_coupled','aligned-component-agreement-v1'),
    'R239':('locked_etail_student','aligned-component-tail-v1'),
    'R240':('locked_cpeak_common','aligned-component-peak-v1'),
    'R241':('locked_grisk_group','aligned-group-risk-v1'),
    'R242':('locked_gscale_scaled','aligned-group-transport-v1'),
    'R243':('locked_dgroup_delayed','aligned-delayed-group-v1'),
}
VARIANTS={
    'robust_handoff':('originals',UPDATED,robust.ARMS,'hold_dominant'),
    'handoff_panel':('background',SOURCE,POLICIES,'choose_either'),
    'route_agreement':('prefix_evidence',CURRENT,ROUTES,'route_agreement'),
    'verified_roster':('originals',UPDATED,(*ROUTES,*LATEST,*ROSTER_ANCHORS),'roster_selective'),
    'confirmed_handoff':('originals',UPDATED,(*ROUTES,*LATEST,*ROSTER_ANCHORS,*LATEST_ROUTES,*CONDITIONAL),
                         'hold_consensus'),
}


def check(cfg):
    require(cfg['solver'] in VARIANTS,'Unknown handoff')
    method,source,policies,primary=VARIANTS[cfg['solver']]
    filename=f'pamf_phase2_scalr_{method}_20261230.json'
    prev=read(Path(__file__).parents[2]/'configs'/filename)
    upstream.check(prev)
    require(cfg['source']==source==prev['run_id'] and
            cfg['units']==[prev['units'][2]] and cfg['arms']==list(policies)
            and cfg['primary']==primary and cfg['paths']==['CPU']
            and all(cfg[k]==prev[k] for k in ('parent','parent_commit','seed','source_data','aligned',
                'open_source','sessions','shots','alignment','reference','cached','prior','source_pair',
                'prior_weight','calibration','memory_source','recipe')), 'Wrong paired matrix')
    rows=cfg['verifiers']
    expected=({**VERIFIERS,**ADDITIONAL,**EXTENDED} if cfg['solver']=='robust_handoff' else
              {**VERIFIERS,**ADDITIONAL} if cfg['solver']=='confirmed_handoff' else VERIFIERS)
    require(list(rows)==list(expected),'Mismatched verifier roster')
    for tag,(key,space) in expected.items():
        row=rows[tag]
        run_id=REFERENCES.get(tag,'20261230-phase2-osr-aligned-wisig-s2026092701-'+tag.lower())
        require(row['arm']==key and row['space']==space and row['run_id']==run_id,
                'Wrong verifier or front end')


def matrix(table,names,ids,sid,key,space):
    require((str(table['space'])==space and str(table['split'])==sid
             and np.array_equal(table['ids'],ids) and np.array_equal(table['names'],names)
             and len(set(ids))==len(ids) and len(set(names))==len(names)
             and list(table['arms']).count(key)==1), 'Mismatched OSR reference')
    values=table['scores'][:,:,list(table['arms']).index(key)].copy()
    require(values.shape==(len(ids),len(names)) and np.isfinite(values).all(),'Bad verification scores')
    return values


def policies(named,physical,joint,table):
    rows=np.arange(len(table))
    results={k:(named[k],table[rows,named[k]]) for k in NOMINATIONS}
    for a,b in [('raw','guarded'),('raw','background'),('guarded','background')]:
        results[a+'_'+b]=(named[b],np.minimum(results[a][1],results[b][1]))
    for mode in ('score','both','either'):
        who,s=choose(named['guarded'],named['background'],physical,joint,table,mode=mode)
        require(np.array_equal(s,results['guarded'][1]) and np.all(table[rows,who]>=s),
                'Changed membership or assigned an unverified name')
        results['choose_'+mode]=who,s
    who,s=results['choose_either']
    results['strict_choice']=who,np.minimum(s,results['raw'][1])
    require(list(results)==list(POLICIES),'Incomplete policies')
    if 'prefix_evidence' in named:
        results.update({k:(named[k],table[rows,named[k]]) for k in MORE})
        for key,a,b in [('raw_spectral','raw','spectral_domain'),('raw_prefix','raw','prefix_evidence'),
                        ('match_prefix','pe_direct','prefix_evidence')]:
            results[key]=named[b],np.minimum(results[a][1],results[b][1])
        results.update(route_scores(named['prefix_evidence'],named['pe_direct'],named['guarded'],named['raw'],table))
        require(list(results)==list(ROUTES) and
                all(np.all(table[rows,j]>=s) for j,s in results.values()),'Unverified nominee')
    if 'originals' in named:
        results.update({k:(named[k],table[rows,named[k]]) for k in LATEST})
        results.update(roster_scores(named,table,results))
        for arm,anchor in ROSTER_ANCHORS.items():
            who,score=results[arm]
            base,before=results[anchor]
            require(np.array_equal(before,score) and np.all(table[rows,who]>=table[rows,base])
                    and np.all(table[rows,who]>=score),'Changed member or unverified identity')
        require(list(results)==list(VARIANTS['verified_roster'][2]),'Mismatched roster policies')
    return results


def predict(cfg,rt,root):
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU-only replay')
    u=cfg['units'][0]
    home=root.parent
    def leaf(k):return dual.folder(home/cfg[k],u)
    cap=dual.inputs(cfg,rt,home/cfg['reference'],u)
    require(read(home/cfg['source']/'predictions_complete.json')==
            dict(status='ALL_PREDICTIONS_FIXED',truth_read=False),'Unfrozen source')
    meta=read(leaf('source')/'complete.json')
    require(meta['capsule_id']==u['capsule_id'] and meta['model']==cfg['aligned'] and
            not meta['truth_read'] and not meta['query_fit'],'Unpaired SCALR source')
    newest=cfg['solver']!='handoff_panel'
    state_hint={'prefix_dir':leaf('source')} if newest else {'background_dir':leaf('source')}
    sources=(*NOMINATIONS,*MORE) if newest else NOMINATIONS
    if cfg['solver'] in ('verified_roster','confirmed_handoff','robust_handoff'):
        state_hint={'originals_dir':leaf('source')}
        sources=(*sources,*LATEST)
    dest=root/'replay'
    dest.mkdir()
    for n,sid in zip(cfg['sessions'],u['splits'],strict=True):
        state=load(leaf('reference'),leaf('cached'),n=n,split_id=sid,steering_dir=leaf('prior'),
                   continuity_dir=leaf('source_pair'),trust_dir=leaf('prior_weight'),stack_dir=leaf('calibration'),
                   memory_dir=leaf('memory_source'),**state_hint)
        names=state.previous.pair.raw.methods[-1].names
        size=n+6
        require(len(names)==size and np.isfinite(state.stats['full'][1]).all(),'Invalid fitted state')
        print('REAL_STATE_PASS',size,flush=True)
        ids=src.query_ids(cap,u,sid)
        with np.load(leaf('source')/f'pred-{n}.npz',allow_pickle=False) as z:
            require(str(z['sid'])==sid and np.array_equal(z['names'],names) and
                    np.array_equal(z['ids'],ids) and len(ids)==1728,'Mismatched SCALR packet')
            named={k:z[k] for k in sources}
            require(all(v.shape==ids.shape and np.all((v>=0)&(v<size)) for v in named.values()),
                    'Incorrect enrollment column')
            a,b=z['subband_z'],z['paired_z']
            legacy={k:z['gate_'+k] for k in sources}
            if cfg['solver']=='robust_handoff':
                direct,paired=z['s_orig_direct'],z['s_originals']
                from .r42_suite_worker import _decisions
                for k,v in [('orig_direct',direct),('originals',paired)]:
                    require(np.array_equal(named[k],_decisions(v,names)[0]),'Different SCALR score table')
        for tag,row in cfg['verifiers'].items():
            key=row['arm']
            prior=home/row['run_id']/'osr'
            if tag in ADDITIONAL or tag in EXTENDED:
                detail=read(prior/'complete.json')
                require(detail['module']==row['space'] and detail['model_seed']==cfg['seed']
                        and detail['recovery_run']==cfg['aligned'] and not detail['query_fit']
                        and not detail['truth_read'], 'Unmatched PAGR evidence')
            with np.load(prior/f'choices-{size}.npz',allow_pickle=False) as f:
                table=matrix(f,names,ids,sid,key,row['space'])
            results=policies(named,a,b,table)
            if cfg['solver']=='confirmed_handoff':
                results.update(verified_routes(named,table,results))
                for name,(anchor,proposal) in CONDITIONAL.items():
                    who,score=results[name]
                    base,s=results[anchor]
                    proposed,t=results[proposal]
                    require(np.array_equal(s,score) and np.array_equal(who,np.where((s>=0)&(t>=0),proposed,base))
                            and np.all((s<0)|(table[np.arange(len(s)),who]>=0)), 'Invalid verified switch')
                require(list(results)==cfg['arms'],'Incomplete confirmation policies')
            with np.load(prior/f'pred-{size}.npz',allow_pickle=False) as ref:
                require(np.array_equal(ref['ids'],ids) and np.array_equal(ref['names'],names)
                        and str(ref['split'])==sid and np.array_equal(ref['y'],named['raw'])
                        and list(ref['arms']).count(key)==1
                        and np.array_equal(ref['score'][:,list(ref['arms']).index(key)],results['raw'][1]),
                        'Source raw nomination differs')
            if tag=='R182':
                require(all(np.array_equal(results[k][1],legacy[k]) for k in sources),
                        'Historical operating point changed')
            if cfg['solver']=='robust_handoff':
                results=robust.policies(names,named,direct,paired,table,results)
                for policy,(_,key) in robust.HOLD.items():
                    who,score=results[policy]
                    original,s=results['raw']
                    contender,t=results[key]
                    require(np.array_equal(score,s) and
                            np.array_equal(who,np.where((s>=0)&(t>=0),contender,original)) and
                            np.all((s<0)|(table[np.arange(len(s)),who]>=0)),'Invalid replacement')
                require(list(results)==cfg['arms'],'Missing confirmed policies')
            with (dest/f'{tag}-{size}.npz').open('xb') as out:
                np.savez_compressed(out,ids=ids,sid=sid,names=names,policies=cfg['arms'],
                    winners=np.stack([v[0] for v in results.values()]),
                    scores=np.stack([v[1] for v in results.values()]))
            print('REPLAY',tag,size,len(ids),len(results),flush=True)
    write(dest/'complete.json',dict(truth_read=False,query_fit=False,capsule_id=u['capsule_id'],
                                  rows=len(cfg['arms'])*4*len(cfg['verifiers'])))


def verify(cfg,root):
    out=root/'replay'
    meta=read(out/'complete.json')
    require(meta==dict(rows=len(cfg['arms'])*4*len(cfg['verifiers']),capsule_id=cfg['units'][0]['capsule_id'],
                       query_fit=False,truth_read=False),'Incomplete replay')
    ids=None
    for n,sid in zip(cfg['sessions'],cfg['units'][0]['splits'],strict=True):
        size=n+6
        for tag in cfg['verifiers']:
            with np.load(out/f'{tag}-{size}.npz',allow_pickle=False) as f:
                if ids is None:
                    ids=f['ids']
                p,s=f['winners'],f['scores']
                require(str(f['sid'])==sid and np.array_equal(ids,f['ids']) and list(f['policies'])==cfg['arms']
                        and len(f['names'])==size and p.shape==s.shape==(len(cfg['arms']),1728)
                        and ((p>=0)&(p<size)).all() and np.isfinite(s).all(),'Wrong replay record')
    write(root/'predictions_complete.json',dict(status='ALL_PREDICTIONS_FIXED',truth_read=False))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('op',choices=['launch','predict','score'])
    parser.add_argument('--config',required=True)
    args=parser.parse_args()
    cfg,rt,root=context(args.config)
    check(cfg)
    if args.op=='predict':
        predict(cfg,rt,root)
    elif args.op=='score':
        from .scalr_handoff_score import score
        score(cfg,root)
    else:
        root.mkdir(exist_ok=False)
        cmd=[sys.executable,'-u','-m',MODULE]
        subprocess.run(cmd+['predict','--config',args.config],check=True)
        verify(cfg,root)
        print('PREDICTIONS_FIXED',flush=True)
        subprocess.run(cmd+['score','--config',args.config],check=True)
        print('SCORED',flush=True)


if __name__=='__main__':
    main()
