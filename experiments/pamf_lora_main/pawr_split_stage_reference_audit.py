"""Score only the frozen raw-reference guard on the earlier stage-transport holdout."""

import argparse
from pathlib import Path

import torch

from . import pawr_split_stage_selector as q


FROZEN = "20261212-phase1-pawr-stage-selector-lora-wisig-s2026121681-r01"
RATE = .20


@torch.no_grad()
def routing(y,state,limit,cut):
    paths,parent,rank,direction,members,(position,gate),prior_cut = state
    end,ref,_,_,_,feature,ctx,s,_ = q.m.previous.observe(y,paths,parent,rank,direction,members,prior_cut)
    z = position(feature.float(),ctx,s)
    b,r = gate(feature.float(),ctx,s,z,q.m.previous.policy(z))
    opp,_,_,clean = gate.values(b,r)
    write = s.any(1)&((opp-.30*clean)>limit)
    protect = (b[:,2:3]>=cut[None])&~write[:,None]
    if not bool(ref.isfinite().all()) or bool((protect&write[:,None]).any()):
        raise ValueError("Invalid or overlapping raw reference fallback")
    return end,ref,write,protect


@torch.no_grad()
def audit(project,out,batch):
    side = "wisig"
    paths,parent = q.prior.source_parent(project,side)
    reader = q.dual.identity.reader(project,side)
    q.study.smoke(paths,parent,reader,side)
    state = (paths,parent,q.ratio.adoption.load_rank(project,side),
             q.ratio.residual.fixed.robust.frozen_raw(project,side),q.ratio.load_paths(project,side),
             q.m.frozen_gates(project,side),q.cg.cross.previous.cutoff(project,side))
    saved = torch.load(project/"runs"/FROZEN/side/"stage-selector.pt",map_location="cpu",weights_only=True)
    if saved["side"]!=side or tuple(saved["names"])!=q.NAMES or saved["dose"]!=q.DOSE:
        raise ValueError("Wrong frozen same-side reference policy")
    limit = saved["threshold"][q.RATES.index(RATE),q.ADOPT.index("clean_opportunity")].cuda()
    cut = saved["clean_cut"].cuda()
    _,_,_,guard = routing(torch.randn(2,256,device="cuda",dtype=torch.complex64),state,limit,cut)
    if guard.shape!=(2,2) or not bool(cut.isfinite().all()):
        raise ValueError("Invalid raw-reference no-query smoke")
    print("PAWR_STAGE_REFERENCE_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)

    bank,holds = q.stage.source_hold(project,side)
    pa,amp,dose,cap = q.compact.teacher(project,side)
    compare = q.ratio.residual.fixed.robust.compare
    results = []
    for hold in holds:
        labels = torch.cat([reader(x.cuda()) for x in bank["clean"][hold.tolist()].split(batch)]).argmax(1)
        views = []
        for view,received in enumerate(q.prior.prev.source_views(project,side,bank,hold)):
            pieces = []
            for i in range(0,len(hold),batch):
                y = received[i:i+batch].cuda()
                end,ref,write,guard = routing(y,state,limit,cut)
                fixed = q.compact.forward(pa,amp,dose,cap,y)
                probe = torch.stack((y,ref,end[:,0],fixed),1)
                hit = q.study.classified(reader,probe,batch,q.dual.identity.CLASSES_PER_SIDE[side]).argmax(2)
                pieces.append(((hit==labels[i:i+len(y),None]).cpu(),write.cpu(),guard.cpu()))
            h,write,guard = (torch.cat(v) for v in zip(*pieces,strict=True))
            raw,ref,dura,pawr = h.T
            every = torch.ones_like(ref)
            rows = {}
            for key,sw in zip(("strict","relaxed"),guard.T,strict=True):
                final = torch.where(sw,raw,ref)
                rows[key] = dict(switches=int(sw.sum()),vs_reference=compare(raw,ref,sw),
                    vs_dura=compare(final,dura,every),vs_pawr=compare(final,pawr,every))
            views.append(dict(rows=len(h),writes=int(write.sum()),reference_vs_dura=compare(ref,dura,every),
                              reference_vs_pawr=compare(ref,pawr,every),guards=rows))
            print("PAWR_STAGE_REFERENCE_VIEW",side,view,len(h),flush=True)
        results.append(views)
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,threshold=cut.tolist(),frozen=FROZEN,
        hold=[len(h) for h in holds],panels=results,claim="Exposed WiSig 1673 source U replay, pseudo-class only."))
    print("PAWR_STAGE_REFERENCE_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("scan",))
    parser.add_argument("side",choices=("wisig",))
    parser.add_argument("project",type=Path)
    parser.add_argument("root",type=Path)
    parser.add_argument("--batch",type=int,default=12)
    args=parser.parse_args()
    audit(args.project,args.root/args.side,args.batch)
